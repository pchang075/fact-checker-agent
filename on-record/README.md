# On Record

On Record checks factual statements in pasted news text or a public article URL. Each result shows the original statement, an evidence verdict and links to the sources. The interface and automated explanations are in English.

## Run locally

Use Python 3.10 or newer. Open this folder after cloning the repository or extracting the ZIP. On Windows, double-click **Launch On Record.cmd**. From a terminal in this folder, run:

~~~powershell
python app.py --open
~~~

The app runs at http://127.0.0.1:8765. Keep the terminal open during the session. For a busy port, run `python app.py --port 8766 --open`. Press Ctrl+C to stop the server.

The base app uses the Python standard library. Paste text and clear **Search online** for an offline demo. Public URL input needs a network connection. For subscription pages or pages that render text after loading scripts, paste the text.

### Enable the local English inference model

On a compatible x64 CPU, install the optional runtime in the Python environment used to launch the app. The installer retrieves and verifies the quantized MiniLM model and tokenizer.

~~~powershell
python -m pip install -r requirements-semantic.txt
python tools/install_semantic_model.py
~~~

The app performs inference on CPU. Check `/api/status` for `"semantic": true`. The reference library, exact archive matches and source retrieval work with the base app. [Model provenance](data/semantic-model/NOTICE.md)

### Enable optional Gemini evidence review

Set `GEMINI_API_KEY` in the terminal environment and launch the app from that terminal. `GEMINI_MODEL` can override the default `gemini-3.5-flash-lite`. With **Search online** selected, the app sends short queries to FactCheck.org and Wikipedia. If Gemini is configured and usable excerpts were found, the app also sends the statement and relevant evidence to Gemini. API usage is subject to the account's quota and billing. [Gemini API reference](https://ai.google.dev/api/generate-content)

## Walkthrough

1. Clear **Search online**. Load **Moon landing, 1969**, click **Check claims** and open the NASA source. Repeat with **Moon landing, 1972**.
2. Load **Viral NASA post**. The archived Ophiuchus claim is contradicted. Open the AFP review or its archived copy.
3. Load **An open question** to show how the tool asks for a concrete claim.
4. Load **NASA article link**. The report shows the fetched title and how many candidate statements were reviewed. Each request checks up to six statements in input order.
5. Enable **Search online** and paste `Wind turbines caused the Texas power outages in 2021.` The tool can retrieve the FactCheck.org review when the service is available. Look for **Related fact-check** when the text has not yielded a verdict.

## How verdicts are produced

The engine splits the input into candidate sentences and evaluates the first six distinct candidates. It checks a small English reference library and an archive of 3,067 historical AVeriTeC records. Exact archived matches inherit a historical annotation with the original claim date. BM25 retrieves nearby records. The optional MiniLM step transfers a verdict for eligible dated English claims only when both statements strongly imply each other and protected details agree. Topical similarity alone yields a related source.

With online search enabled, the app consults FactCheck.org and Wikipedia for unresolved statements. The optional Gemini step evaluates retrieved evidence and must return an exact, attributable passage to issue a decisive verdict. Wikipedia snippets appear as leads. The app excludes evidence from the submitted article's host when analyzing a link.

An **Unverified** result can mean that evidence is missing, the sentence depends on context, or a related source does not address the claim precisely. The system is designed for English-language claims and has limited coverage of recent news. The report covers the displayed statements.

## Verify the project

~~~powershell
python -m unittest discover -s tests -v
python -B tools/evaluate.py
python -B tools/evaluate.py --without-semantic
~~~

The evaluation is a small, sourced diagnostic set for this project. Archive replays and paraphrases reuse claims present in the index. [Dataset attribution](data/NOTICE.md)
