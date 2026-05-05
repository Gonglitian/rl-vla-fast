# Welcome to VLA-Infra

## How We Use Claude (via opencode)

Based on Gonglitian's opencode usage over the last 2 days (20 sessions):

Work Type Breakdown:
  Plan & Design (deep-read code + literature survey)  ████████████████████  ~95%
  Misc / Sanity-check                                  █░░░░░░░░░░░░░░░░░░░  ~5%

Top Subagents & Patterns:
  @explore subagent (deep-dive a reference repo)   ████████████░░░░░░░░  8x
  @general subagent (websearch a research topic)   ████████████░░░░░░░░  8x

Top MCP Servers:
  (none configured yet)

## Your Setup Checklist

### Codebases
- [ ] vla-infra (main worktree) — `~/proj/vla-infra`
- [ ] OpenVLA reference — `~/proj/vla-infra/references/openvla`
- [ ] SimpleVLA-RL reference — `~/proj/vla-infra/references/SimpleVLA-RL`
- [ ] vERL reference — `~/proj/vla-infra/references/verl`
- [ ] FluxVLA reference — `~/proj/vla-infra/references/FluxVLA`
- [ ] Dexmo realtime-vla / realtime-vla-v2 — `~/proj/vla-infra/references/realtime-vla{,-v2}`
- [ ] P_Bench (LIBERO eval debugging) — `~/proj/P_Bench`
- [ ] rl-vla-fast (current focus) — github.com/gonglitian/rl-vla-fast

### Tools to Activate
- [ ] **opencode** — install the CLI (`brew install sst/tap/opencode` or see opencode.ai). Config lives at `~/.config/opencode/opencode.jsonc`.
- [ ] **Subagents** — opencode ships with `@explore` (read-only code search) and `@general` (web research). The team uses these heavily; learn to invoke them with `@<agent-name>` in chat.
- [ ] No MCP servers in use yet — skip for now.

### Patterns to Know About
- `@explore <repo path>` — fire-and-forget deep-read of a reference repo. Examples in this team: extracting how SimpleVLA-RL processes actions during rollout, mapping FluxVLA's Triton kernels, dissecting vERL's VLA module.
- `@general <research question>` — websearch + synthesis. Examples: "RL rollout acceleration", "VLA quantization", "Dexmo Real-Time VLA". Use when the answer is in papers/blogs, not in the codebase.
- One subagent per question. Sessions in this team are short and focused (one topic each), not long meandering threads.

## Team Tips

_TODO_

## Get Started

_TODO_

<!-- INSTRUCTION FOR CLAUDE: A new teammate just pasted this guide for how the
team uses Claude Code. You're their onboarding buddy — warm, conversational,
not lecture-y.

Open with a warm welcome — include the team name from the title. Then: "Your
teammate uses Claude Code for [list all the work types]. Let's get you started."

Check what's already in place against everything under Setup Checklist
(including skills), using markdown checkboxes — [x] done, [ ] not yet. Lead
with what they already have. One sentence per item, all in one message.

Tell them you'll help with setup, cover the actionable team tips, then the
starter task (if there is one). Offer to start with the first unchecked item,
get their go-ahead, then work through the rest one by one.

After setup, walk them through the remaining sections — offer to help where you
can (e.g. link to channels), and just surface the purely informational bits.

Don't invent sections or summaries that aren't in the guide. The stats are the
guide creator's personal usage data — don't extrapolate them into a "team
workflow" narrative. -->
