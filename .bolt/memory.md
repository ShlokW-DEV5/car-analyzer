# Project memory

## Product intent & audience

- Car performance/efficiency simulator built as a Streamlit (Python) app — no frontend JS; npm diagnostics are noise (no package.json).
- Users configure vehicles (weight, power, torque, rpm, gearing, drag, wheels), simulate/compare multiple cars, and get efficiency/power insights.
- Audience: car enthusiasts comparing configurations; wants control over specs, not just generic presets.

## Brand personality & voice

- "Cockpit" vibe: technical but approachable; assistant explains changes plainly and flags what couldn't be verified.

## Visual design & UX direction

- Dark theme with gradient header, accent underline, darker sidebar, rounded metric cards, styled tabs and buttons.
- Prefer form-driven workflows: presets (Hatchback, Sedan, SUV, example cars) load all specs into editable form fields (stable field keys) rather than auto-inserting into charts.
- Tabs organize sections (comparison vs. Predictions); charts visualize economy-vs-speed sweet spots.

## Decisions, constraints & rationale

- Gear count options: 4–8, each prefilled with realistic ratio sets, user-overridable under "Advanced".
- Comparison redesign: preset loader + editable specs before saving; saved cars persist across reloads.
- Predictions tab: recommended idle speed, most efficient city/highway cruising speeds with gear + rpm, economy at those points, rpm range for best response; physics helpers in a separate module.
- Environment: Python packages (Streamlit etc.) initially missing; now installed — the sandbox CAN run the app live. Validation should use real runs (server start + sample analyses), not just syntax checks.
- Baseline sanity values from a live run: sample sedan ≈ 9.1 s 0–100, ≈ 22.5 km/L; gear counts 4, 7, 8 verified end to end.
- Per rules, `.bolt/prompt` (when present) governs global instructions; no sensitive credentials stored here.

## Open questions & assumptions

- Prediction accuracy (idle speed, optimal rpm/speeds) is model-based, not validated against real-world data.
- Persistence mechanism for saved cars may need confirmation (session vs. file storage).
- Assumed realistic default ratios per gear count are acceptable starting points.