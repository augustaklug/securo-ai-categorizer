# AI categorizer for Securo

[Português (Brasil)](README.pt-BR.md)

A [Securo](https://github.com/securo-finance/securo) plugin that suggests a category for transactions that have none, with a language model you choose and your own API key.

It doesn't touch Securo's core. It runs in the plugin runner on Python's standard library alone, and talks to Securo only through its public API, with a token limited to `transactions:write` and `categories:read`.

## How it works

Every hour, or once a day at the time you choose (and whenever you press **Run now** on the connection), the routine:

1. Reads the transactions with no category that the model hasn't seen, your categories, and examples of how you categorized recent transactions.
2. Sends the transactions to the model in small groups.
3. Writes each answer on the transaction itself:
   - **A category fits:** applies it, flags the transaction with the note `[ai 92%] reason` and adds the tag `#ai`. It is always the best fit from your own list; a low number (under 50%) tells you it's a guess.
   - **No category fits:** applies nothing and flags with `[ai +] "Suggested name": reason`. The plugin never creates categories: create it if you agree, and apply it.
   - **Below the minimum confidence, when you set one:** leaves the row with no category and flags it with `[ai 60%?] "Category": reason`.
   - **No answer:** flags with `[ai ?]` and adds the tag.

You review in Securo's **flagged** list: fix the category when it's wrong and clear the flag. Filtering by the `#ai` tag shows everything the model touched.

The tag is the plugin's memory. A tagged transaction is never sent again. To ask for another suggestion, remove the tag (and the category) from the transaction.

Left out: transactions split across categories, transfer legs, ignored ones, other people's shared expenses and a mortgage payment's principal.

## Provider and model

Each provider is an **integration** of the plugin. When you add the connection, Securo shows the list and you pick one:

| Integration | Key from | Host |
|---|---|---|
| OpenRouter | openrouter.ai | `openrouter.ai` |
| OpenAI | platform.openai.com | `api.openai.com` |
| Anthropic (Claude) | Claude Console | `api.anthropic.com` |
| Google Gemini | Google AI Studio | `generativelanguage.googleapis.com` |

The **model** is a required text field with no default. Type the id as the provider writes it (for example `openai/gpt-...` on OpenRouter). The plugin checks the name against the provider's live list:

- `?` lists the models your key can use, newest first. On OpenRouter they come with the price per million tokens (input/output), and only those from OpenAI, Anthropic and Google that take structured output.
- `?text` searches all of them (`?mistral`, `?flash`).
- A wrong name returns the closest ones.

The list shows as the routine's error, on the connection itself. Fix the field in **Edit** and the routine runs again at once.

**Second model** (optional): gets only what the first one didn't decide with confidence, before anything is written. Use a stronger model of the same provider.

### Why it is built this way

- **A closed list of providers.** A plugin reaches only the hosts its manifest declares, and whoever installs it sees and accepts each one. "Any OpenAI-compatible URL" can't be offered, nor local models (the egress proxy refuses private addresses). For other models (Mistral, DeepSeek, Llama), use OpenRouter.
- **One integration per provider**, not a "provider" field. A plugin's form has text and file fields only; the list of integrations is the one real picker Securo offers.
- **No default model.** Model names age in months and every call is paid by you. A built-in default would break for everyone the day the provider retired it, and would spend on a model you didn't choose.

## Fields

| Field | Required | What it is |
|---|---|---|
| API key | yes (secret) | The chosen provider's key |
| Model | yes | The model's id, or `?` to list |
| Second model | no | For what the first can't decide |
| Tag | no | Marks what the model has seen. Default `ai`. Letters, digits, `-` and `_` only |
| Minimum confidence | no | From 0 to 100. A category given with less than this is named in the flag, not applied. Empty: always applied |
| Per day | no | Transactions sent per day. Default 500 |
| Daily time | no | `06:00`, or `06:00 -03:00` with a time zone. Empty: every hour |

### Daily time

Without it, the routine runs every hour. With it, it runs once a day: on Securo's first call after that time, so within the hour. The time zone goes with it, as an offset (`-03:00`) or a name (`America/Sao_Paulo`); with none, the time is UTC. **Run now** and saving the connection run at once, at any time.

## Cost

The plugin charges nothing; the provider bills each request to your account. To keep spending in check:

- With no new transaction, no request is made.
- The daily limit covers both models together. It starts again at 00:00 UTC. "Run now" after it is spent shows an error saying so; the schedule's own runs wait quietly.
- A request with no readable answer is retried once; after that the transaction is left to you.
- If a whole run fails (key, credit, time), the routine errors and Securo spaces out the next attempts.
- Requests ask for low reasoning effort (medium on the second model), where the model takes it.

Use a small, cheap model as the first. Each request carries the category list, up to 150 examples and 15 to 25 transactions.

## Privacy

Sent to the provider you chose: the description, date, amount, currency and type of each transaction with no category, the category the bank reported, the names of your categories and groups, and descriptions of transactions you already categorized (the examples). Not sent: notes, account names, balances, payees or anything from other screens. A transfer's description can contain a person's name.

All four hosts appear in the install preview, but each connection talks only to its own provider's host.

## Run time

The plugin runner ends a call after `PLUGINS_CALL_TIMEOUT` (60 seconds unless the instance changed it). With 60 seconds a run sends some 60 to 120 transactions and goes on the next hour. To clear a long queue faster, or to use a slow model, set `PLUGINS_CALL_TIMEOUT=600` in Securo's environment for the `plugins-runner` service and recreate it.

## Install

In **Settings > Plugins**, find "AI categorizer", install it and click **Add connection**. Only the workspace owner can install a plugin with code.

To try a local copy without publishing, see "Test your plugin locally" in [securo-finance/plugins](https://github.com/securo-finance/plugins).

## What was tested

- `python -m pytest`: simulated providers and Securo.
- With `SECURO_BACKEND=/path/to/securo/backend`: the manifest passes Securo 0.24's validator, the plugin loads the way the runner loads it (`python -I -S host.py`), and runs once against Securo's real API with a token limited to the manifest's scopes.
- In real use: OpenRouter. OpenAI, Anthropic and Gemini follow each provider's documentation (December 2026) and haven't been used with a real key yet.

## Limits

- No screen of its own to accept or reject: Securo doesn't let a plugin add pages. Review happens in the flagged list.
- No batch API (half the price, answers within 24 hours).
- Error messages are in English: the plugin doesn't know the language of whoever is looking.

## License

AGPL-3.0-only, the same as Securo.
