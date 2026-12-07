# Hyundai Showroom Assistant

A retrieval-augmented chat assistant that answers questions about Hyundai vehicles using brochures you upload. It lists features, compares models and variants, and recommends a model for a customer's needs. Every answer cites the brochure and page it came from, and says so when the brochures don't cover a question.

## How it works

1. **Upload**: a PDF is saved and read page by page with `pypdf`. Scanned (image-only) PDFs are rejected with a clear message.
2. **Index**: text is split into overlapping ~900-character chunks, stored in SQLite with document and page number, and indexed with TF-IDF (unigrams + bigrams).
3. **Retrieve**: the question is checked for model names (Alcazar, Creta, i20, Aura, ...). For comparisons, chunks are retrieved separately for each model so one brochure can't crowd out the other.
4. **Answer**: the top excerpts are given to Claude with strict rules: use only the excerpts, cite `[S#]`, write "Not stated in brochures" for gaps, never guess specs. If the best match is weak, the app declines without calling the model.
5. **No API key?** The app still works as a search tool and shows the matching passages.

Stack: FastAPI, SQLite, scikit-learn, vanilla JS frontend. Passwords are hashed with PBKDF2-SHA256 (200k rounds, per-user salt); sessions use signed JWTs (12 h).

## Run locally

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then edit it
export $(grep -v '^#' .env | xargs)
uvicorn backend.app:app --reload
```
Open http://localhost:8000, create an account, upload brochures under **Documents**, then ask questions in **Chat**.

## Environment variables

| Name | Purpose |
|---|---|
| `JWT_SECRET` | Long random string. Required in production, otherwise logins reset on restart. |
| `ANTHROPIC_API_KEY` | Enables written answers and comparison tables. |
| `CLAUDE_MODEL` | Defaults to `claude-sonnet-4-6`. |
| `DATA_DIR` | Where the SQLite file and PDFs live. Mount a persistent disk here. |

## Deploy (Render, Railway or Fly.io)

1. Push this folder to GitHub.
2. Create a web service from the repo using the included `Dockerfile`.
3. Set `JWT_SECRET` and `ANTHROPIC_API_KEY`, and attach a persistent disk mounted at `/data`.
4. Open the URL, register, and upload the brochures so reviewers see a working library.

Free tiers often lose files on restart, so use a disk and upload the brochures after deploying.

## Test questions

- List the key features of the Hyundai Alcazar.
- Compare the Alcazar and the Creta on engine, safety, comfort and technology.
- Compare the Alcazar variants.
- I drive in the city and carry four people. Should I pick the i20 or the Aura?
- What is the Alcazar's boot space? (Should answer only if a brochure states it.)
- What is the Creta's on-road price? (Should say the brochures don't cover it.)

## Known limits

- Retrieval is keyword-based (TF-IDF). It is fast and runs offline but can miss paraphrases; swapping in an embedding model is a contained change in `search()`.
- Brochures are shared by all signed-in users.
- Tables inside PDFs can extract with scrambled column order. Always check the cited page for critical specs.

## Demo video checklist (2-3 min)

Register, log in, upload Alcazar, Creta, i20 and Aura brochures, show them reaching Ready, run the four test questions, open Sources on one answer, then ask an unsupported question to show the refusal.
