# Five Questions to Ask Before Trusting an AI Tool

A one-page checklist for managers, buyers, and teams evaluating any forecasting or decision-support tool.

---

### 1. Does it beat a simple rule of thumb?
Ask to see the AI compared against a basic baseline (such as *"same day last week"* or *"last month's average"*). If the vendor only shows an accuracy percentage without a simple benchmark, you cannot tell whether the AI is adding real value or just repeating obvious patterns.

### 2. Was it tested fairly on the future, without peeking?
Check that the tool was evaluated on **strictly newer data** than it was trained on, and only using information that would genuinely exist at decision time (for example, before midnight for tomorrow's plan). Random train/test splits and "future" inputs create fake accuracy that disappears in live use.

### 3. Does it show uncertainty, not just one confident number?
A single number (*"demand will be 4,100 MW"*) hides risk. Look for a range such as an **80% prediction band (`p10` to `p90`)**, and verify that roughly 80% of real outcomes actually land inside that band over time.

### 4. Where does it fail — holidays, bad weather, or rare events?
Headline averages hide dangerous blind spots. Ask for error broken down by **hour of day, weekends, public holidays, and noisy inputs** (for example, when weather forecasts are off by 2°C). Always keep a human check for unusual days.

### 5. Can it explain *why* in plain language, using data you actually have?
Before acting on a surprise prediction, you should be able to see its **top drivers** (e.g., temperature drop, bank holiday, recent demand) in plain words. And confirm the model was trained on data like yours — a national grid model's method transfers to a local business, not its raw numbers.
