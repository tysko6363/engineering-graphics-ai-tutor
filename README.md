# Engineering Graphics AI Tutor

A learning prototype that combines AI-assisted problem interpretation with a deterministic geometry engine and step-by-step drawings.

The project began when a friend struggled with engineering graphics assignments and general AI assistants could not produce sufficiently reliable geometric constructions. The core design separates language interpretation from mathematical execution: the model proposes a structured plan, and code computes and checks the construction.

## What is implemented

- React and TypeScript workspaces for geometric tasks, photo analysis, construction chat, solids and drawing sheets.
- FastAPI endpoints with typed request validation.
- A construction graph with dependency ordering, operation/type validation, symbolic calculations through SymPy and geometric constraint checks.
- Numerical geometry modules using NumPy and specialized surface algorithms. Exact symbolic results and numerical approximations are distinct.
- Front, top and right orthographic views, lesson steps, SVG rendering and drawing-sheet SVG/PDF export.
- OpenAI integration for image interpretation and structured construction proposals. Ambiguous and unsupported inputs have explicit outcomes.
- MCP tools and an interactive widget. A host assistant can supply a formalized problem without a separate OpenAI key on the MCP server.
- Optional CadQuery support for the implemented CAD operations, including a threaded-joints template and drawing sheets with sections, dimensions and a title block. MCP exposes these through `tutor_build_cad`, `tutor_final_sheet` and `tutor_save_sheet`.

This is a prototype, not a universal solver or a certified CAD system. Passing validation establishes the checked relationships for a supported formalization; it does not prove that an AI interpreted every original problem correctly.

## Architecture

```mermaid
flowchart LR
    U[Text or problem image] --> W[React workspaces]
    W --> API[FastAPI routers]
    API --> AI[OpenAI structured proposal]
    AI --> P[Pydantic plan validation]
    API --> P
    P --> G[Construction graph]
    G --> E[SymPy and geometry modules]
    E --> C[Constraint and scene checks]
    C --> S[Scene steps and projections]
    S --> W
    S --> D[SVG and PDF drawing sheet]
    H[Host assistant] --> MCP[MCP tools]
    MCP --> P
    MCP --> E
    S --> V[MCP widget]
```

```mermaid
sequenceDiagram
    participant User
    participant Planner
    participant Engine
    participant Viewer
    User->>Planner: Problem statement or photo
    Planner->>Engine: Typed operations and input literals
    Engine->>Engine: Validate graph and execute dependencies
    Engine->>Engine: Check required relationships
    alt Supported and valid
        Engine->>Viewer: Computed scene and lesson steps
        Viewer->>User: Projections and construction explanation
    else Ambiguous or unsupported
        Engine->>User: Clarification or explicit failure
    end
```

### Code map

| Area | Files |
|---|---|
| API composition | `backend/app/main.py` |
| Image interpretation | `backend/app/photo.py` |
| AI proposal adapter | `backend/app/construction_chat.py` |
| Graph contracts and execution | `backend/app/construction.py` |
| Goal-directed deterministic planning | `backend/app/goal_planner.py` |
| Basic geometry and task contracts | `backend/app/geometry.py`, `geometry_tasks.py` |
| Corrections and validation | `corrections.py`, `condition_review.py`, `scene_validation.py` |
| Drawing output | `drawing_sheet.py`, `drawing_sheet_api.py` |
| MCP server and widget | `mcp_tutor.py`, `mcp_widget.html` |
| React workspaces | `frontend/src/` |

## Local setup

Python 3.11+ and Node.js 22.18+ are required. The recorded local checks used Node.js 24.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".\backend[dev]"
Copy-Item .env.example .env
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Open the local URL printed by Vite. Its development proxy sends `/api` calls to port 8000. On macOS/Linux, use `.venv/bin/python` instead of the Windows executable path.

The mathematical examples do not require a key. For live AI/photo mode, set `OPENAI_API_KEY` only in the repository-root `.env`. AI requests can incur provider charges. The frontend must never receive this key.

For optional CAD support, install `"./backend[cad]"` into the same environment. Do not interpret a missing optional dependency as successful CAD execution.

## MCP

From `backend`, run `../.venv/Scripts/python.exe -m app.mcp_tutor` for local streamable HTTP on port 8787, or append `--stdio` for a client-managed process. The included plugin config uses the Windows virtual environment path; adapt that interpreter path for other operating systems.

The server binds to loopback. This repository does not provide production internet authentication, rate limiting or a public hosting configuration. Review the tool set before connecting a client: some tools can download supplied attachments or export files locally.

## Demonstration cases

These already existed in `backend/app/construction_examples.py` and are computed by `construction.run`:

| Example ID | Construction | Expected output |
|---|---|---|
| `distance-to-plane` | Midpoint of A(0,0,2), B(6,4,8), projected onto z=1 | H=(3,2,1), distance=4 mm |
| `two-planes` | Intersection x=2, y=3, closest point to A(8,-1,7) | H=(2,3,7) |
| `sphere-section-chord` | Sphere R5, section z=3, diameter along x | Section radius=4 mm, chord=8 mm |

The separate portfolio replays exported scene JSON as an **Interactive Demo**. It does not call a live AI model or backend. Exact answers originate in this engine; SVG coordinates are rendering approximations.

## Verification

```powershell
cd backend
..\.venv\Scripts\python.exe -m pytest -q
cd ../frontend
npm test
npm run build
```

The test suite covers geometry, unsupported/degenerate cases, correction contracts, API validation, mocked AI interactions, MCP behavior and export modules. Mocked AI tests do not establish live provider accuracy. Local verification results and remaining limits are recorded in `VERIFICATION.md`.

## Limitations

- Only implemented task families and construction operations are supported.
- A photograph may not define exact dimensions, orientation or the selected problem variant. User clarification can be necessary.
- General natural-language correctness is not guaranteed by geometric consistency alone.
- Symbolic operations are exact where implemented; surface sampling, visibility and display curves may be approximate.
- The web application requires a Python backend. Only the separate precomputed portfolio demonstration is static.
- The plugin interpreter configuration is Windows-oriented.
- The original project contains local study materials that are intentionally excluded from this publication copy.
- Automated checks do not replace visual validation of a particular engineering drawing.

## Role and development process

Rostyslav Panas defined the concept, requirements and architecture, coordinated AI agents, integrated components, tested behavior and investigated defects. AI-assisted development is part of the workflow. This repository does not claim commercial experience, certified engineering accuracy or sole manual authorship of every line.

## Publication boundary

This is a selected source copy prepared for a new repository. Original history and local credentials were not copied. It contains no Neluni source and no private Unity source. Repository visibility must be approved by the owner before upload. No open-source license is assigned without the owner's choice.
