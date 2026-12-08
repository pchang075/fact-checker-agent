# On Record teammate guide

**AI and LLM in Data Science · STAT 695**

On Record checks English factual statements from pasted text or a public article URL. In **Evidence report**, each card shows the original statement, a verdict, the method, and any source links. The project lives in the repository’s [on-record folder](https://github.com/pchang075/fact-checker-agent/tree/main/on-record).

## Start the app

Install [Python 3.10 or newer](https://www.python.org/downloads/). The baseline and offline replay use the Python standard library and need no API key or Python packages.

- **Windows ZIP.** Extract the entire On Record system ZIP. Open the extracted folder containing `app.py` and double-click **Launch On Record.cmd**. Keep the terminal window open.
- **Git checkout.** Clone the team repository, then open PowerShell in the app folder and run:

  ~~~powershell
  git clone https://github.com/pchang075/fact-checker-agent.git
  Set-Location .\fact-checker-agent\on-record
  python -B app.py --open
  ~~~

  If the repository is already cloned, open its `on-record` folder and run only the Python command. If `python` is unavailable but the Windows Python launcher is installed, use `py -3 -B app.py --open`. The app usually opens at [127.0.0.1:8765](http://127.0.0.1:8765). Use the address printed in the terminal if it opens on another port. Press **Ctrl+C** in that terminal to stop the server.

The **Analysis mode** menu includes Standard, ReAct (Gemini), ReAct (Groq), and Training replay. If the browser opens an older release, close that tab and use the address printed by **Launch On Record.cmd**.

## Try the three workflows

### 1. Standard

1. Under **Analysis mode**, select **Standard**. Choose **Paste text** and clear **Search online** for the offline examples.
2. Under **Try an example**, choose **Moon landing, 1969** and click **Check claims**. Look for **Supported** and the NASA reference. Repeat with **Moon landing, 1972** for **Contradicted**, or **An open question** for **Unverified**. **Viral NASA post** shows an exact historical match and links to the original publisher and its archived copy. With local models enabled, **Prince and Nike** shows an archived source and its cosine similarity. Change the year to 1972 for a close match that still returns **Unverified**.
3. Try **Article link** with a complete public URL, or use **NASA article link**. The app still contacts the submitted publisher when **Search online** is off. That switch controls the search for additional evidence. If a paywall, login, script-rendered page, or network error prevents text extraction, click **Paste article text** and paste the relevant paragraphs you can access.
4. To see online retrieval, enable **Search online** and try an unresolved public claim. The app searches FactCheck.org and Wikipedia for potential leads. A **Related fact-check** is a lead to read. The author's full wording and evidence determine whether it settles the claim.

Standard reviews up to the **first six distinct candidate statements** in input order. For a long article, use the displayed count to see how much was reviewed and submit any remaining passages separately.

### 2. Training replay

Select **Training replay** under **Analysis mode**. The app fills the built-in claim, “Wind turbines were the primary cause of the February 2021 Texas power outages.” Click **Run replay**. The expected result is **Contradicted**, with a **Training simulation** notice, **Simulated tool actions**, and a fixed sequence of **Search reviews → Read a review → Finish**. Open the reference to see the [published FactCheck.org review](https://www.factcheck.org/2021/02/wind-turbines-didnt-cause-texas-energy-crisis/).

The replay runs the same local controller against packaged observations and scripted model replies. It runs offline and covers the built-in claim. Opening the publisher link in your browser still needs a connection.

### 3. Live ReAct

1. For Gemini, use **Gemini settings** to connect a key before choosing **ReAct (Gemini)**. For Groq, start the server with `GROQ_API_KEY` configured and choose **ReAct (Groq)**.
2. Keep **Search online** checked. Select **Allow Gemini to process the claim and evidence for this check.** or the corresponding **Allow Groq** checkbox, then click **Check claims**. Try a public English statement that local evidence cannot already resolve, such as the Texas claim from the replay pasted manually.
3. Read **Agent actions**, the application’s visible tool trace. A live model run can choose a different action order from the replay or return **Unverified**. Check the explanation, cited passage, and any stop reason.

Live ReAct reviews the **first candidate statement**. A strong local match can finish before reaching the provider, so the **Method** field may show a local reference or archived fact check with no agent trace. A trace from **Training replay** verifies the offline demonstration. A successful credentialed request verifies live provider behavior.

## Configure your own Gemini API key on Windows

Open **Gemini settings** at the top of the app, paste the key into the password field, and select **Test and use key**. When the app says **Connected to Gemini**, choose **ReAct (Gemini)** to check a claim. The key stays in the local server's memory until you click **Clear session key** or stop the server. The following PowerShell method is an alternative for development.

1. Sign in to [Google AI Studio’s API Keys page](https://aistudio.google.com/apikey). Create a key for a Google Cloud project you are permitted to use. Account access, usage limits, and any charges depend on the selected project. [Google’s API key guide](https://aistudio.google.com/docs/api-key)
2. In PowerShell, change to the folder containing `app.py`. Run the commands below and paste the key at the masked prompt. Use a local, private terminal and keep the key out of the repository, chat, screenshots, and the app’s text fields.

   ~~~powershell
   $geminiSecret = Read-Host 'Paste your Gemini API key' -AsSecureString
   $env:GEMINI_API_KEY = [System.Net.NetworkCredential]::new('', $geminiSecret).Password
   Remove-Variable geminiSecret
   try {
       python -B app.py --port 0 --open
   } finally {
       Remove-Item Env:GEMINI_API_KEY -ErrorAction SilentlyContinue
   }
   ~~~

3. Use the new browser tab or the printed localhost address. Port `0` asks Windows to assign a free port and ensures this instance picks up the terminal's settings. A server that was already running keeps its original environment. Press **Ctrl+C** in the new server’s terminal when you finish.

The app accepts `GEMINI_API_KEY` and falls back to `GOOGLE_API_KEY`. The Gemini default is `gemini-3.5-flash-lite`. `GEMINI_MODEL` can override it for both workflows, and `GEMINI_REACT_MODEL` overrides it for ReAct alone. On the local `/api/status` page, `react_providers.gemini: true` reports that a key is present. A successful request confirms that the key and selected model work with the account.

Gemini has two roles. In **Standard**, the app performs retrieval first and may ask Gemini once to assess the resulting evidence. In **ReAct (Gemini)**, Gemini can choose a tool, observe its actual result, and decide which action to take next. **ReAct (Groq)** runs the same controller with Groq. Use `GROQ_API_KEY` for Groq. With online evidence search enabled, search terms go to external lookup services. Hosted model calls receive the checked statement and relevant retrieved evidence. [Gemini function calling](https://aistudio.google.com/docs/function-calling) · [Groq tool calling](https://console.groq.com/docs/tool-use/local-tool-calling)

## Follow the code during the demo

1. The browser submits the text or URL to `/api/check`. `checker.py` extracts the article if needed, keeps original sentence wording, and selects distinct candidates in input order.
2. Standard and ReAct both start with local checks. The curated reference library covers a small set of facts, while the AVeriTeC archive contains 3,067 historical verification records. BM25 finds a shortlist of archive statements. With the optional embedding model, cosine similarity ranks the shortlist by how close the statement vectors are. A separate MiniLM model checks entailment in both directions for eligible dated statements. The code checks details such as dates and numbers before accepting an archive verdict. [AVeriTeC dataset](https://fever.ai/dataset/averitec.html)
3. For an unresolved statement in live ReAct, `react_agent.py` supplies the model with tool definitions. The model selects `search_reviews`, `read_review`, or `finish`. The Python controller validates the request, runs the approved tool, and sends the observation back for the next model turn. For example, a search can return a registered source ID that the model then chooses to read. A model can also finish with insufficient evidence. The run allows up to two retrieval actions and up to three model responses.
4. The final result has a verdict, an explanation, and citations with source IDs and quotes. For a definite verdict, the server checks that each citation refers to a registered source and appears verbatim in an eligible passage. This check establishes where a quotation came from. The reader can open it to assess whether the evidence addresses the exact statement. The **Agent actions** trace shows the recorded actions and outcomes.

### How this connects to STAT 695

| Course material                                                              | Where it appears                                                                                                                                               |
| ---------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Lecture 04, **Embeddings and cosine similarity**, PDF page 11                 | `similarity.py` encodes each statement, normalizes its vector, and uses the dot product to rank archived matches. The report shows the score beside its source. |
| Lectures 16–17, **AI Agents and LLM API Calls**                              | Python makes server-side model requests with provider-specific configuration.                                                                                  |
| Lectures 18–19, **Prompt Engineering, Structured Output and LLM Tool Calls** | Task instructions define the evidence rules. Function schemas constrain arguments, and Python validates the structured verdict and source references.          |
| Lectures 20–21, **MCP and chatbots with tools**                              | The controller exposes tools as direct local Python functions. MCP is another way to expose tools and is outside the current implementation.                   |
| Lecture 22, **A ReAct chatbot with human-in-the-loop**                       | The model can choose the next action after a tool observation. On Record asks for permission before the initial hosted call. The loop then runs automatically. |
| Lectures 24–25, **Gemini APIs and ReAct orchestration**                      | The Gemini option and the loop demonstrate model/tool orchestration for news verification.                                                                     |

Use **Modules** in the [STAT 695 Canvas course](https://rutgers.instructure.com/courses/422655) to find `STAT695_Syllabus_Wu.pdf` and the corresponding `STAT695-Lecture-NN.pdf` handouts. For the live walkthrough, connect a visible tool trace and the architecture to the lecture concepts and to the validation steps used during development. [Instructor announcement](https://rutgers.instructure.com/courses/422655/discussion_topics/5055337)

## File map

Paths below are relative to the app folder.

| File | Role |
| --- | --- |
| `README.md` | Setup, usage, model installation, and verification commands. |
| `TEAM_GUIDE.md` | Teammate walkthrough and code map. |
| `Launch On Record.cmd` | Windows launcher. Locates a compatible Python interpreter and opens the app. |
| `Install Optional Models.cmd` | Creates a local Python environment and installs or verifies the two optional CPU models. |
| `.gitattributes` | Keeps Windows launcher and model license files in their expected line endings. |
| `.gitignore` | Excludes local artifacts, caches, environment files, and model downloads. |
| `app.py` | Local HTTP server. Serves the interface, runs Gemini connection tests, and accepts checks. |
| `checker.py` | Request validation, sentence selection, mode routing, verdict aggregation, and coverage. |
| `article_fetch.py` | Fetches public articles and extracts readable text. Checks redirects and response limits. |
| `archive.py` | Matches historical statements and ranks related archive records using BM25. |
| `evidence.py` | Looks up the curated reference library and returns potential Wikipedia leads. |
| `news_search.py` | Searches FactCheck.org for related published reviews. |
| `semantic.py` | Optional local MiniLM inference with bidirectional entailment and eligibility rules. |
| `similarity.py` | Optional CPU sentence embeddings and cosine ranking of retrieved archive statements. |
| `gemini.py` | Gemini connection test, Standard-mode evidence assessment, and citation validation. |
| `react_agent.py` | Runs the bounded tool loop, tool registry, observations, Groq adapter, replay, and action trace. |
| `gemini_react.py` | Gemini provider adapter for model-directed tool calls and their observations. |
| `requirements-semantic.txt` | Dependencies for optional local CPU inference. |
| `web/index.html` | Form, mode selector, examples, and report layout. |
| `web/app.js` | Browser state, example selection, API requests, and result and trace rendering. |
| `web/style.css` | Interface styles and responsive layout. |
| `data/NOTICE.md` | Archive attribution, license, upstream revision, and build instructions. |
| `data/averitec.jsonl` | Compact archive of historical claims, ratings, reasons, dates, and review links. |
| `data/evidence.json` | Curated reference facts and their source URLs. |
| `data/semantic-model/NOTICE.md` | Model provenance, pinned upstream revision, install notes, and file hashes. |
| `data/semantic-model/LICENSE.txt` | Apache 2.0 license for the optional model. |
| `data/similarity-model/NOTICE.md` | Embedding model provenance, pinned hashes, and license reference. |
| `tools/build_archive.py` | Rebuilds the compact archive from the pinned upstream dataset. |
| `tools/install_semantic_model.py` | Downloads and verifies optional model files. |
| `tools/evaluate.py` | Runs the offline diagnostic evaluation and prints coverage and errors. |
| `tests/fixtures/evaluation.json` | Sourced evaluation statements and expected verdicts. |
| `tests/test_article_fetch.py` | Article extraction, redirects, input handling, and size-limit tests. |
| `tests/test_evidence.py` | Reference matching and candidate-source lookup tests. |
| `tests/test_gemini.py` | Tests for evidence quotes, source IDs, and lead-only rejection. |
| `tests/test_news_search.py` | Tests retrieval, matching, and failure handling. |
| `tests/test_react_agent.py` | Tests tool sequencing, budgets, replay, and invalid output handling with mocked provider replies. |
| `tests/test_react_submission.py` | Tests Standard compatibility, fixed replay, ReAct permission, and one-claim coverage. |
| `tests/test_gemini_react.py` | Tests Gemini tool-call request and response handling with mocked replies. |
| `tests/test_gemini_submission.py` | Tests Gemini mode routing and provider consent. |
| `tests/test_similarity.py` | Tests cosine ranking and fallback when the model cannot score a statement. |

## Reproduce the checks

From the app folder:

~~~powershell
python -B -m unittest discover -s tests -v
python -B tools/evaluate.py
python -B tools/evaluate.py --without-semantic
~~~

The diagnostics use a small set of manually chosen, sourced statements. Some cases replay or paraphrase claims in the existing archive, so use the results to explain coverage on these cases. The provider tests use fixtures and mocks. Live credentials and a real request are needed to verify a hosted run.

The Git checkout includes model licenses and install instructions. Windows users with compatible x64 hardware can double-click **Install Optional Models.cmd** and restart the app. The baseline and offline replay work before installing the models. These commands install the same optional models in an active Python environment:

~~~powershell
python -m pip install -r requirements-semantic.txt
python tools/install_semantic_model.py --with-similarity
python tools/install_semantic_model.py --check --with-similarity
~~~

Restart the app and visit `/api/status` on the local server address. The response reports `"semantic": true` for entailment and `"similarity": true` for the embedding model when available.
