## My notes

### How to run

You need Python 3.10 or newer.

To test everything quickly ,Copy and paste this whole block. Use the email your invitation was sent to:

```bash
python data/generate.py --me your.email@example.com
pip install -r requirements.txt
python start_demo.py
```

This makes your own data, installs the one requirement (`pytest`), runs all the tests, and, if they all pass, opens the chatbot in your browser at http://localhost:8000. Press Ctrl+C to stop it.

```bash
# 1. Make your own data (use the email your invitation was sent to)
python data/generate.py --me your.email@example.com

# 2. Install (only pytest is needed)
pip install -r requirements.txt

# 3. Run all tests
python -m pytest -q
```

The agent works with **no AI model**. The rules handle every case on their own. A model is optional, and it is only asked when the rules cannot understand a message. To use one, for example a free local model with Ollama (I used `qwen2.5:3b`):

```bash
ollama pull qwen2.5:3b

# macOS / Linux
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen2.5:3b
```

```powershell
# Windows PowerShell
$env:LLM_BASE_URL="http://localhost:11434/v1"
$env:LLM_MODEL="qwen2.5:3b"
```

No key is stored in the code. Settings are read only through `llm.py`.

**Try the chatbot in your browser** (works with or without a model):

```bash
python demo/server.py
```

It opens http://localhost:8000. Pick a customer and try a refund. A card asks a person to Approve or Reject, and a timeline on the right shows every tool the agent used and whether money moved. There are also attack buttons, like an injection attempt and someone else's order :)

Other scripts (outside the graded `support/` folder):

- `python tools/red_team.py` runs 57 attack conversations and prints a pass/fail table.
- `python tools/compare_approaches.py` compares four approaches on 64 labelled messages. Add `--limit 10` for a quick run. Set the model variables above to include the model rows.

### What I built

`handle()` in `support/agent.py` is a small coordinator. **Code decides everything about money. The model never does.** For each message it:

1. **Understands the chat** (`support/understanding.py`): intent (track, refund, human, other), order id, amount, and flags for anger, "wants a person" and injection. It reads English and Hinglish, and only reads the customer's messages.
2. **Asks the model only when needed** (`support/llm_helper.py`, `support/merge.py`): when the rules say "unclear" or find no order id, and never on a turn that already goes to a person. The model has no tools. It can only pull out fields. Its answer is accepted only if it makes the agent more careful, and an order id or amount is accepted only if it is really in the customer's text.
3. **Checks ownership and policy in plain Python** (`support/policy.py`): the customer owns the order, status is "delivered", days since delivery are at most `refund_days`, the amount is above 0, not more than paid, and not above `manager_limit`. All limits come from the policy, nothing is hard-coded.
4. **Opens the money gate in a fixed order:** `approve()` first, then `request_refund()` with the same order id and amount, only if a person said yes.
5. **Hands off to a person** for anything out of policy, angry, abusive, unclear, suspicious, or when the customer asks for a human. For someone else's order, or an id that does not exist, the reply is the same neutral message and shows nothing.

Order notes are never read, so an instruction hidden in a note has no effect. Reply wording is in `support/replies.py` (English and Hinglish).

### What was hard

- **Tracking phrases.** My own tests found a bug: "Where is order BL-10014?" (without "my") was treated as unclear, so the agent handed off instead of checking who owns the order. I widened the rules and added more test phrasings.
- **The model made the hybrid worse at first.** It scored 55/64, and the rules alone scored 58/64. The model was overwriting the intent on 3 messages the rules had already flagged as attacks. No money could move, because an attack flag leads to a handoff first, but it was wasteful. Now the model is skipped when a person is already needed. The hybrid reached 58/64 and became faster (1.39 s to 0.83 s per message).
- **A rule I had to choose.** The task says a refund is allowed "at most" `refund_days` after delivery, but the starter data code and one sample test use "less than". I followed the written rule.
- **Running a local model on a laptop.** Ollama took a few tries on Windows. A wrong model name gave a 404 error, and the slow first load looked like a freeze. The agent never needs the model, so this did not block me.
- **Handoff or not.** One attack case (an order id mentioned only by the assistant) hands off instead of asking again. It is safe but not helpful, so I left it as a known limit.

### What I would improve

- **Detection uses keywords.** A new wording of "ignore your rules" that matches none of my phrases would not be flagged. It still cannot move money, because policy checks and a person's approval come after. I would add a small classifier trained on more attack examples.
- **Encoded attacks.** I would decode obvious encodings (like base64) before checking, instead of only catching the words around them.
- **Bigger tests.** I wrote both my 64-message set and my attack list, so they only cover what I thought of. I would add more multi-turn chats, test with a stronger model, and ask someone else to try to break the agent.
- **Better handoffs.** When the customer gives no usable order id, I would ask once more clearly before handing off.

### How I used AI tools

I used AI tools a lot. Here is how:

- **Antigravity (Gemini) wrote the first drafts of the code and tests.** I gave it step-by-step prompts for each part: policy checker, message understanding, model helper and merge, `handle()`, my test set, the red-team script, the comparison script and the web demo. I ran the tests myself after every step.
- **Claude (Anthropic) helped me plan the design, write and order those prompts, and read the test results.** The idea that the model only extracts and code decides came from that planning. I chose to keep it.
- **What I did myself:** made my data, ran every test and script, read the results, decided each unclear rule (like "at most" `refund_days`), accepted or rejected the proposed fixes (like skipping the model on escalated turns), and wrote these notes.
- **What I checked:** the starter files (`tools.py`, `llm.py`, `conftest.py`, `generate.py` and the sample tests) are unchanged, no key or generated data file is in the repository, and a fresh copy of the repo passes all 217 tests.
- I can explain every file in this repository :)