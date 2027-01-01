# Project memory

## Product intent & audience

- Car performance/efficiency simulator built as a Streamlit (Python) app — no frontend JS; npm diagnostics are noise (no package.json).
- Users configure vehicles (weight, power, torque, rpm, gearing, drag, wheels), simulate/compare multiple cars, and get efficiency/power insights.
- Audience: car enthusiasts comparing configurations; wants control over specs, not just generic presets.

## Brand personality & voice

- "Cockpit" vibe: technical but approachable; assistant explains changes plainly and flags what couldn't be verified.

## Visual design & UX direction

- Dark theme with gradient header, accent underline, darker sidebar, rounded metric cards, styled tabs and buttons.
- Prefer form-driven workflows: presets (Hatchback, Sedan, SUV, example cars) load all specs into editable form fields (fields need stable keys) rather than auto-inserting into charts.
- Use tabs to organize sections (e.g., comparison vs. Predictions); charts to visualize economy-vs-speed sweet spots.

## Decisions, constraints & rationale

- Gear count options: 4–8, each prefilled with realistic ratio sets, user-overridable under "Advanced".
- Car comparison redesigned: preset loader + editable specs before saving; saved cars persist across reloads (client/session-side persistence).
- Predictions tab shows recommended idle speed, most efficient city/highway cruising speeds with gear + rpm, economy at those points, and rpm range for best response; physics helpers live in a separate module.
- Sandbox lacks Python packages; validation done via syntax checks and code review, not live runs.
- Per rules, `.bolt/prompt` (when present) governs global instructions; no sensitive credentials stored here.

## Open questions & assumptions

- Assumed realistic default ratios per gear count are acceptable starting points.
- Prediction accuracy (idle speed, optimal rpm/speeds) not validated against real-world data — model-based estimates only.
- Persistence mechanism for saved cars may need confirmation (session vs. file storage).
</arg_value>