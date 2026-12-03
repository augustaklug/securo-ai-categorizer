# Changelog

## 0.4.0

- Minimum confidence: an optional field, from 0 to 100. A category the model gives with less than that is not applied; the row is flagged with `[ai 60%?] "Category": reason` so you can apply it yourself. With a second model set, those rows go to it first. Empty keeps applying every guess.

- "Run now" with the day's limit already spent shows an error saying so and when it starts again, instead of ending as a run that worked. The schedule's own runs stay quiet.

## 0.3.0

- Daily time: an optional field runs the routine once a day at the time you choose, instead of every hour.
- An icon for the catalog, and the README in English and Portuguese.

## 0.2.x

- The best-fitting category is always applied, flagged with its confidence; when none fits, the note carries the name the model would create.
- A category is found however the model wrote its name (another separator, "e" for "&", the "(transfer)" mark).
- Interest, yield and dividends are treated as income, not as a transfer.
- The second model respects the daily limit.

## 0.1.x

- First version: OpenRouter, OpenAI, Anthropic and Google Gemini, with a model you type and check against the provider's list.
