# IntentIQ

IntentIQ is an e-commerce marketing workspace for reviewing historical visits, estimating purchase intent, comparing behavioral segments, and deciding which sessions deserve attention.

## Design read

Editorial analytics for marketing users and a classroom demonstration. Energy 1, rhythm 2, motion 1. A calm reading surface supports mixed compositions for specific tasks. Motion comes from native interaction feedback.

## Tokens

| Role | Token |
|---|---|
| Canvas, panel, sidebar | `#FAF8F3`, `#F1EEE6`, `#F1EEE6` |
| Text and secondary text | `#202820`, `#505C51` |
| Primary action and focus | `#20563F`, `#20563F` |
| Rules and control boundaries | `#D7D4C9`, `#7C8278` |
| Charts | Forest `#20563F` for score and primary series, brown `#934621` for negative contribution or the second series, grey `#505C51` for references |
| Status | Forest `#20563F` for confirmation, brown `#934621` for caution, brick `#9B352A` for errors. Each state includes text. |
| Type | Local system sans for controls and data. Serif page titles at 2–2.75 rem add editorial hierarchy. Body 1 rem, supporting text at least 0.875 rem, chart labels 12 px. |
| Spacing | 4, 8, 12, 16, 24, 32 and 48 px. Smaller gaps connect labels to values. Larger gaps separate decisions. |
| Borders | 1 px lines and small corners. Section rules group related evidence. |
| Focus | 2 px visible outline with 2 px offset. Native keyboard and focus order. |

## Composition and behavior

- Group the native sidebar into Workspace, Strategi and Model so someone can reach an analysis without opening evaluation first. Keep the page paths for existing links.
- Put the action first on each task page. Label results with their source, including historical observations, uploaded or authored inputs, and test snapshots.
- Use a ruled score and decision line as a recurring motif. Reserve green for the primary action, score or data series so the next decision stands out.
- Use a comparison table for aligned results and charts where position or trend adds information. Include text summaries or tabular values for the relevant charts.
- Keep required manual fields visibly blank at the start. Example mode discloses every supplied value. Retain drafts across navigation and invalidate results when the input changes.
- Use a compact native sidebar on large screens and its built-in mobile menu. Below roughly 640 px, stack narrow inputs and make action buttons comfortable to tap. At tablet widths, use only compact pairs. Tables may scroll within their own viewport. Page content must fit at 390 px.
- Keep attribution in the sidebar. Technical definitions, assumptions and model evidence appear where someone needs them.

## Implementation plan

1. Move navigation and landing content to the marketing workflow, keeping the existing page paths.
2. Rework single-session input, side-by-side comparison and audience CSV around explicit submissions, validation and readable results.
3. Reframe segment, campaign and evaluation views around their evidence and limitations. Retain the existing inference and simulation calculations.
4. Run the baseline regression suite, add interaction coverage, check original artifacts against Git, and iterate using a rendered browser at four viewport sizes.
