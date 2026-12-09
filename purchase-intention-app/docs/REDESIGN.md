# IntentIQ redesign report

Local review on `feat/della-deployment-qa`, starting at `41f1052`. The prior opening screen gave model metrics the same priority as marketing tasks. Session inputs were split across technical tabs and immediately displayed predictions from prefilled values. Comparison and batch scoring provided results with limited guidance on how to interpret or prioritize them.

## Information architecture and workflow

- **Workspace** starts with literal links to single-session analysis and CSV upload. Ringkasan shows observed conversion and segment statistics with their source stated. Analisis Pengunjung exposes every dataset example value and starts manual entry empty. Submit to analyze. Editing inputs clears the corresponding result. Bandingkan Sesi shows two independently scored profiles, an explicit percentage-point difference, and a CSV export. Analisis Audiens provides a valid template, row-level validation, ranking, filters and a complete export.
- **Strategi** pairs segment share and historical conversion with behavior and rule-based actions. Simulasi Kampanye displays its cost and margin assumptions, compares targeting strategies on held-out sessions and identifies its closest sampled point to the model threshold. The existing objective and threshold sweep remain in use. The threshold control now spans the full sweep, including 96% to 98%.
- **Model** gives Data Uji and Performa Model their own area. The views retain held-out outcome filters, random selection, confusion matrix, evaluation curves, importance and contributions. Monthly history stays on Ringkasan. The PCA and K-Means selection evidence lives with Segmen Pengunjung.
- The eight pages use the same route paths as the checkpoint. The audience view retains the current file and result across in-app navigation. The upload or result can be replaced or cleared. Reloading the browser starts a new session.

[DESIGN.md](../../DESIGN.md) defines the warm palette, focus styles, type, spacing, chart encodings and responsive composition. Native widgets and navigation preserve familiar focus and selection behavior. The source of every result is visible on the task page. The score line repeats across reports and uses words alongside color.

## Changed files

| File | Purpose |
|---|---|
| `DESIGN.md` | Product positioning, design tokens, decisions and implementation plan |
| `.streamlit/config.toml`, `purchase-intention-app/.streamlit/config.toml` | Matching themes for both launch directories |
| `purchase-intention-app/streamlit_app.py` | Page routing, grouped navigation and attribution |
| `purchase-intention-app/workspace_ui.py`, `purchase-intention-app/workspace.css` | Read-only data access, shared formatting and contributions, keyed styles, focus and touch affordances |
| `purchase-intention-app/session_ui.py` | Grouped 17-feature entry, shared validation feedback, session results and sensitivity |
| `purchase-intention-app/session_compare.py` | Two-profile comparison, contributions and report export |
| `purchase-intention-app/audience_ui.py` | CSV intake, row feedback, prioritization and export |
| `purchase-intention-app/strategy_views.py` | Historical overview, segment profiles and campaign simulation |
| `purchase-intention-app/model_views.py` | Held-out session inspection and evaluation figures |
| `purchase-intention-app/tests/test_streamlit.py` | Updated comparison submission test and eight interaction cases |
| `purchase-intention-app/README.md`, `purchase-intention-app/docs/DEPLOYMENT_QA.md` | Current usage, QA and demo flow |
| `purchase-intention-app/docs/REDESIGN.md` | This handoff and audit |

The diff against the checkpoint is empty for `core.py`, `validation.py`, Flask, the archived extension, dependencies and CI. Both inference engines, threshold `0.354`, the 17 features, preprocessing, contribution calculations and recommendation rules still use the existing artifacts and shared logic. All six protected files match the supplied SHA-256 manifest and upstream Git baseline `d9476e9b3fc8eca82ebd78ee926240e278072fde`.

## Automated verification

| Check | Result |
|---|---|
| Original suite before edits | 48 passed in 4.60 s |
| Final complete suite | 56 passed in 4.92 s, including the 48 original cases and eight added cases. JUnit at `/tmp/datamining-uas-redesign-qa.xml`. |
| Artifact manifest | 6 of 6 OK |
| Real-model preflight | Membeli 0.949696, Riset, tidak membeli 0.132832, Langsung keluar 0.002682 |
| Dependency consistency | `pip check` found no broken requirements |
| Upstream artifact diff | Empty |
| Whitespace | `git diff --check` passed |

## Browser evidence

Headless Chrome loaded the original overview at 1440 × 900 before edits. The report below records final browser coverage separately from Streamlit AppTest results.

| Viewport | Pages rendered | Evidence |
|---|---|---|
| 1440 × 900 | 8 of 8 | Expanded desktop navigation, `/tmp/intentiq-final-1440-*.png` |
| 1280 × 800 | 8 of 8 | Expanded desktop navigation, `/tmp/intentiq-final-1280-*.png` |
| 768 × 1024 | 8 of 8 | Compact navigation, `/tmp/intentiq-final-768-*.png` |
| 390 × 844 | 8 of 8 | Stacked task links and profiles, `/tmp/intentiq-final-390-*.png` |

All 32 renders had equal page scroll and client widths and no Streamlit exception element. The phone-width result chart fit within 358 px of content. The app links, disclosures, submit buttons and comboboxes measured 44 px high after correction. Tables can scroll within their own bounds.

| Workflow | Observed in Chrome |
|---|---|
| Ringkasan | Opened the monthly history disclosure and followed both task links. |
| Analisis Pengunjung | Opened the example values, submitted all three examples, checked stale-score clearing and opened contributions and the sensitivity chart. Switched to manual entry, opened both advanced groups and submitted empty inputs. Then entered all 17 values with comma decimals and reproduced 13,28%. AppTest also verified a fractional-count error. |
| Bandingkan Sesi | Opened the two value disclosures, submitted the profiles, measured +81,69 pp, downloaded a two-row CSV with full-precision scores, entered edit mode with the keyboard and recomputed. |
| Analisis Audiens | Downloaded the template, uploaded it via the Chrome file input and processed three rows with one above threshold. Checked threshold filtering and the order control, downloaded all three output rows, navigated away and back, cleared the file and checked a row 1 error against a modified CSV. The picker showed a 10 MB limit after correction. |
| Segmen Pengunjung | Selected Langsung Pergi and opened the PCA and model-selection charts. |
| Simulasi Kampanye | Reached the 98% threshold with the keyboard. The full-range slider and historical assumptions rendered. |
| Data Uji | Filtered to Riset Mendalam and used random selection on the held-out sessions. |
| Performa Model | Loaded Precision–Recall, switched to ROC, and opened feature importance. |

At 390 px, Space opened and closed the native sidebar. Shift+Tab moved from the submit button to the disclosure and Tab returned to submit, with a measured 2 px outline. Enter ran the analysis and rendered 13,28%. Streamlit retains its mobile drawer after selecting a route until the user closes it. See `/tmp/intentiq-final-mobile-menu.png` and `/tmp/intentiq-final-mobile-session-result.png`.

The browser logs and CSVs are available under `/tmp/intentiq-*.log` and `/tmp/intentiq-downloads/` for local review. Direct links caused Streamlit to try the health and host-config URLs under the page path. The framework retried at the root and each page rendered. The console recorded those fallback 404s and no uncaught JavaScript exceptions in the matrix.

## Antislop delivery audit

The six installed skills were applied in DURING mode. The audit covers the custom product UI and records the scope of the browser checks.

### Hard Gate

| Rule | Evidence |
|---|---|
| R-02 | PASS. The final source scan found no em dashes in authored Streamlit copy. |
| R-03 | PASS for the 32 viewport renders and measured app task controls. Physical touch and the on-screen keyboard remain outside this check. |
| R-17 | PASS. Dataset counts, cluster shares and model metrics trace to the protected data and metadata. Campaign costs are editable scenario inputs. |
| R-18 | N/A. The app has no testimonials. |
| R-23 | PASS. The brief supplied the name and navigation direction. The interface uses native controls, charts and a text wordmark. |
| R-24 | PASS. The eight destinations resolve in Chrome. |
| R-25 | PASS for the app palette. Ink against canvas is 14.28:1, muted copy 6.62:1, white on forest 8.52:1 and the strong outline border against the sidebar 3.40:1. Native widget states have the coverage listed above. |
| R-26 | PASS for the exercised app controls. Submission, source changes, navigation, filters and downloads have visible effects. |
| R-27 | PASS. Scoring has a pre-submission state, spinner, result and validation feedback. Tests include empty files, malformed rows and an empty audience filter. |
| R-28 | N/A. Methodology is explained in workflow context. |
| R-32 | Verified for the mobile drawer, Tab and Shift+Tab around the analysis form, Enter to submit, the comparison edit control, selectboxes and campaign slider. Full assistive-technology coverage remains open. |
| R-33 | PASS. Presentation changes are implemented in the Streamlit modules, theme files and stylesheet. |
| R-34 | PASS for the configured light theme. IntentIQ adds no theme toggle. |
| R-35 | Partial. All eight pages and primary workflows ran in Chrome. The record does not cover every built-in chart and table toolbar action or every accessibility mode. Full delivery-gate sign-off remains open. |
| R-36 | PASS. No live traffic, incremental campaign effect, performance or deployment claim appears in the UI. |
| R-37 | PASS. The design read, dials and tokens were written before UI implementation. |
| R-38 | PASS. Examples, charts and exports use the existing data and inference engine. Manual values are blank until entered. |
| R-39 | PASS for app-authored semantics. Each route has an H1, title and visible input labels. The shared stylesheet adds pointer and focus treatment. Streamlit supplies the document shell and native widgets. |
| R-40 | PASS for app-authored mechanisms. Data and engines are cached, sensitivity is computed on opening, charts reserve height and no custom remote media or script is loaded. Web Vitals were not measured. |

### Purpose-Gate

| Rule | Evidence |
|---|---|
| R-01 | PASS. Forest indicates the action or primary score. Brown encodes the secondary comparison or a downward contribution. |
| R-04 | PASS. Iconography comes from native control affordances. Page names use text. |
| R-06 | PASS. Serif titles group the reading surface. System sans keeps controls and data compact. |
| R-07 | N/A. Gridlines appear only inside data charts. |
| R-08 | N/A. Task links use action text. |
| R-09 | N/A. The interface uses explicit classifications and plain source captions. |
| R-10 | N/A. Surfaces are opaque. |
| R-12 | PASS. Section rules and native widget outlines establish boundaries. |
| R-13 | N/A. There are no glows. |
| R-14 | PASS. Reports use tables, decision lines and grouped forms according to the task. |
| R-19 | PASS. Motion is limited to interaction feedback. The stylesheet respects reduced motion. |
| R-22 | N/A. Visuals encode observed or modeled data. |

### Liveliness

| Check | Evidence |
|---|---|
| Dials | PASS. Energy 1, rhythm 2, motion 1. |
| Consistency | PASS. Task pages use narrow controls, split comparison when space permits and full-width evidence. |
| Focal point | PASS. Ringkasan starts with the primary task link. Result screens start with the score and decision. |
| Whitespace | PASS. A rule separates title and introduction from the working area. |
| Accent | PASS. Forest is reserved for active analysis, the primary series and the brand wordmark. |
| Motif | PASS. The ruled score line recurs across analysis, comparison, audience, campaign and model screens. |
| Design read | PASS. The product and design language are recorded in `DESIGN.md`. |

### Craftsmanship and quality locks

| Rule | Evidence |
|---|---|
| C-1 | PASS. Design choices and their reasons are recorded in `DESIGN.md`. |
| C-2 | PASS for app workflow controls. The interaction record covers destinations, submissions, filters and CSV. |
| C-3 | PASS. Content serves analysis, audience decisions, campaign assumptions or model transparency. |
| C-4 | PASS for the tested viewports and workflow states. See the keyboard and physical-device coverage limits above. |
| C-5 | PASS. Claims refer to source data, model outputs or explicit assumptions. |
| R-05 | PASS. The overview, paired profiles, CSV workflow and model reports use different compositions. |
| R-11 | PASS. Slight rounding is confined to the native component theme. |
| R-15 | PASS. Links and buttons name their tasks in Indonesian. |
| R-16 | PASS. Copy states input requirements and explains output measures, with technical terms retained where needed. |
| R-20 | PASS. Historical context and the score decision line give the workspace a consistent identity. |
| R-21 | PASS. The app uses the light editorial palette in the brief. |
| R-29 | PASS. Warm neutrals and forest carry the interface. Brown provides a distinct chart series. |
| R-30 | PASS. The layout follows the project data and decisions. |
| R-31 | PASS. Typography, layout, borders, color and spacing have documented reasons. |

The companion checks covered UI hierarchy, natural copy, contrast, keyboard operation, reflow and comment hygiene. Comments in the new presentation modules explain only persistence behavior or the supported stylesheet hook. The analytical limitations remain near the relevant outputs.

## Release handoff

Review the local diff and the JUnit evidence, then make a local commit. For an external release, the owner must authorize publication, complete the existing privacy review, run CI on the reviewed branch and record a cloud smoke test. See [Deployment and QA](DEPLOYMENT_QA.md) for the existing procedure. The redesign is local and uncommitted.

The browser checks used one desktop Chromium build. Verify the same paths with touch and on-screen keyboard behavior on a physical phone before release. For a manual pass, open the local app in responsive mode at the widths above, tab from the sidebar to each page action, run example and manual analysis, compare two profiles, upload the template, and open the model charts. Repeat at 200% zoom and check that focus, input controls, results and downloads remain reachable. Table-level horizontal scrolling is intentional.

