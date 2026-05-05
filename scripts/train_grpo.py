"""
GRPO Training — NF4 Quantized OpenVLA-OFT + LoRA + LIBERO
Key fixes: 4-bit quantization (4.3GB), correct padding_idx (32000), unnorm_key (libero_10_no_noops)
"""
import os, sys, time, json, numpy as np
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, torch.nn.functional as F
from transformers import BitsAndBytesConfig, AutoTokenizer
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from src.rl_vla_fast.model.modeling_prismatic import OpenVLAForActionPrediction, OpenVLAConfig
from src.rl_vla_fast.model.processing_prismatic import PrismaticImageProcessor
from src.rl_vla_fast.utils.paths import CHECKPOINT_DIR, ensure_dirs

CFG = {
    "task_suite": "libero_10", "n_tasks": 4, "n_samples": 4,
    "max_steps": 50, "temperature": 3.0, "lr": 1e-4,
    "clip_high": 0.28, "clip_low": 0.2,
    "total_iterations": 30, "warmup_runs": 3,
    "cam": ["agentview"], "unnorm_key": "libero_10_no_noops",
    "save_every": 5,
}
OFT_CKPT = "/data3/zhixu/P_Bench/checkpoints/openvla_oft/openvla-7b-oft-finetuned-libero-spatial-object-goal-10"
OPENVLA_BASE = "/data3/zhixu/P_Bench/checkpoints/openvla_libero_finetuned/openvla-7b-finetuned-libero-10"

def grpo_advantage(rewards, groups, eps=1e-6):
    adv = torch.zeros_like(rewards)
    for g in groups.unique().tolist():
        m = (groups == g)
        if m.sum() < 2: continue
        r = rewards[m]; mu, std = r.mean(), r.std()
        adv[m] = (r - mu) / (std + eps) if std > eps else (r - mu)
    return adv

def make_env(suite_name, task_id, cam):
    from libero.libero import benchmark; from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()[suite_name]()
    bddl = suite.get_task_bddl_file_path(task_id)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_names=cam,
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True,
        control_freq=20, camera_heights=224, camera_widths=224)
    env.seed(0); return env, suite.get_task(task_id).language

def rollout_step(model, env, instruction, cam, processor, tok):
    obs = env.reset()
    traj = {"images": [], "actions": [], "success": 0.0}
    for step in range(CFG["max_steps"]):
        img_arr = obs[f"{cam[0]}_image"]
        img = Image.fromarray(img_arr[::-1])

        pv = processor.preprocess([img])["pixel_values"]
        pv = torch.from_numpy(pv).cuda().bfloat16()
        inputs = tok(f"OUT: {instruction}\nASSISTANT:", return_tensors="pt")

        with torch.no_grad():
            action, _ = model.generate_action_verl(
                input_ids=inputs.input_ids.cuda(), attention_mask=inputs.attention_mask.cuda(),
                pixel_values=pv, padding_idx=tok.pad_token_id,
                unnorm_key=CFG["unnorm_key"], do_sample=True, temperature=CFG["temperature"])

        act = np.array(action[0, 0])
        act[-1] = 1.0 if act[-1] > 0.5 else -1.0
        act[-1] = -act[-1]
        act = act + np.random.randn(*act.shape) * 0.3  # exploration noise
        traj["images"].append(img)
        traj["actions"].append(act.copy())
        obs, r, d, _ = env.step(act.tolist())
        if d: traj["success"] = 1.0; break
    return traj

def main():
    ensure_dirs()

    # Load processor + tokenizer
    processor = PrismaticImageProcessor.from_pretrained(OFT_CKPT)
    tok = AutoTokenizer.from_pretrained(OPENVLA_BASE, trust_remote_code=True)
    pad_id = tok.pad_token_id

    # NF4 + LoRA model
    print("Loading NF4 model...")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    model = OpenVLAForActionPrediction.from_pretrained(OFT_CKPT, quantization_config=quant, torch_dtype=torch.bfloat16)
    model = prepare_model_for_kbit_training(model)
    # Fix vision backbone to bfloat16 (NF4 only quantizes LLM)
    if hasattr(model, "vision_backbone"):
        model.vision_backbone = model.vision_backbone.bfloat16()
    if hasattr(model, "backbone") and hasattr(model.backbone, "vision_backbone"):
        model.backbone.vision_backbone = model.backbone.vision_backbone.bfloat16()
    peft_cfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0,
        target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
        bias="none", task_type="CAUSAL_LM")
    model = get_peft_model(model, peft_cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable: {n_train:,} | VRAM: {torch.cuda.memory_allocated()/1e9:.1f}GB")

    # Warmup
    dummy = Image.fromarray(np.random.randint(0,255,(224,224,3),dtype=np.uint8))
    for _ in range(CFG["warmup_runs"]):
        pv = processor.preprocess([dummy])["pixel_values"]
        inputs = tok("OUT: w\nASSISTANT:", return_tensors="pt")
        with torch.no_grad():
            _ = model.generate_action_verl(input_ids=inputs.input_ids.cuda(),
                attention_mask=inputs.attention_mask.cuda(),
                pixel_values=torch.from_numpy(pv).cuda().bfloat16(),
                padding_idx=pad_id, unnorm_key=CFG["unnorm_key"], do_sample=False, temperature=1.0)
        torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    print(f"  Warmup done | VRAM: {torch.cuda.max_memory_allocated()/1e9:.1f}GB\n")

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=CFG["lr"])
    task_ids = list(range(CFG["n_tasks"]))
    groups = torch.repeat_interleave(torch.arange(len(task_ids)),
                                      torch.full((len(task_ids),), CFG["n_samples"]))
    print(f"GRPO: {CFG['total_iterations']} iters, {CFG['n_tasks']}t×{CFG['n_samples']}s")
    print("-" * 60)

    for it in range(CFG["total_iterations"]):
        t0 = time.time(); model.train()

        # Rollout
        all_trajs = []
        for tid in task_ids:
            for _ in range(CFG["n_samples"]):
                env, inst = make_env(CFG["task_suite"], tid, CFG["cam"])
                traj = rollout_step(model, env, inst, CFG["cam"], processor, tok)
                env.close(); all_trajs.append(traj)

        rewards = torch.tensor([t["success"] for t in all_trajs], dtype=torch.float32)
        advantages = grpo_advantage(rewards, groups)
        mean_succ = rewards.mean().item()

        # Policy update: sample steps with non-zero advantage
        optimizer.zero_grad()
        steps_taken = 0
        total_loss = torch.tensor(0.0, device="cuda", dtype=torch.float32)

        for i, traj in enumerate(all_trajs):
            adv = advantages[i].detach()
            if abs(adv.item()) < 1e-4 or len(traj["images"]) == 0:
                continue
            idx = np.random.randint(0, len(traj["images"]))
            img = traj["images"][idx]
            target = torch.from_numpy(np.array(traj["actions"][idx])).float().cuda()

            pv = processor.preprocess([img])["pixel_values"]
            pv = torch.from_numpy(pv).cuda().bfloat16()
            inputs = tok(f"OUT: {traj.get('instruction', 'test')}\nASSISTANT:", return_tensors="pt")

            try:
                action_out, _ = model.generate_action_verl(
                    input_ids=inputs.input_ids.cuda(),
                    attention_mask=inputs.attention_mask.cuda(),
                    pixel_values=pv, padding_idx=pad_id,
                    unnorm_key=CFG["unnorm_key"], do_sample=False, temperature=1.0)
                pred = torch.from_numpy(action_out[0, 0]).float().cuda()
                mse = F.mse_loss(pred, target, reduction="mean")
                total_loss = total_loss + adv * mse
                steps_taken += 1
            except: pass

        if steps_taken > 0 and total_loss.requires_grad:
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            optimizer.step()

        dt = time.time() - t0
        vr = torch.cuda.max_memory_allocated() / 1e9
        print(f"iter {it+1:3d}/{CFG['total_iterations']} | succ={mean_succ:.2f} | "
              f"r={[int(r) for r in rewards]} | a={[f'{a:.1f}' for a in advantages]} | "
              f"loss={total_loss.item():.3f} | st={steps_taken} | {dt:.0f}s | {vr:.1f}G")

        if (it+1) % CFG["save_every"] == 0:
            torch.save({"iter":it, "model":model.state_dict(), "opt":optimizer.state_dict()},
                       os.path.join(CHECKPOINT_DIR, f"grpo_iter{it+1}.pt"))

    print(f"\nDone. Peak VRAM: {torch.cuda.max_memory_allocated()/1e9:.1f}GB")

if __name__ == "__main__":
    main()
