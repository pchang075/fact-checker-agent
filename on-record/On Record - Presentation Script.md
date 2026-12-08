# On Record presentation script

**A ReAct Agent for Evidence-Based News Verification**

STAT 695, Rutgers University

The talk runs 20 minutes, including the demo. The five-minute Q&A follows. Timings are cumulative and include time to point to the slides. Open the [demo video](https://github.com/pchang075/fact-checker-agent/blob/main/on-record/demo/On%20Record%20-%20Full%20Walkthrough.mp4) and the local app before class. Keep the app ready with the Moon landing, 1969 example loaded in Standard mode and Search online cleared.

## Slide 1. On Record (0:00–1:00)

Think of a news story you received in a group chat. The event might be real, but one sentence could give the wrong date or attribute a quote to the wrong person. If we give the whole story a single label, it is hard to tell which part to revise and why. We built On Record to check specific statements and show readers the evidence behind each result. It takes English text or a public article link. I will explain how we turn that input into a report, where the model makes decisions, and how we tested the code Codex helped us build.

## Slide 2. One story can contain conflicting claims (1:00–2:00)

Here are two statements about the same mission. In the first, Apollo 11 landed on the Moon in 1969. In the second, the year is 1972. The statements differ by one detail, and that detail changes the verdict. NASA's mission history supports 1969 and contradicts 1972. If the evidence cannot settle a statement, On Record returns Unverified and may show the closest available sources. That distinction helps someone checking a forwarded message or an editor checking one disputed detail. They can open the source themselves and see which part of the statement it actually addresses.

## Slide 3. From a claim to an evidence report (2:00–4:00)

The browser starts with two input paths. For pasted text, the server works directly from what the user submitted. For a public URL, the server tries to extract readable article text. If that fails, the user can paste the passage they can access. In both cases we keep the claim wording visible and split the text into distinct candidate statements. The report shows how many candidates were reviewed, so the reader can decide which remaining passage to check next.

The first evidence path uses a small reference library and a historical archive of published fact-checks. The archive search uses BM25 to find candidates with useful terms, then optionally reranks those candidates using cosine similarity between sentence embeddings. We will look at a concrete pair on slide five. The final report shows the original claim, the result, and source links where evidence is available.

The mode controls what happens when local evidence is inconclusive. Standard checks up to six candidates, and it can add online searches when the user enables them. ReAct focuses on the first candidate because it may take multiple model calls to investigate that statement. In that mode, a hosted model can choose its next tool based on the evidence it has already seen. Both paths return findings in the same report so readers can compare them without learning a different interface.

## Slide 4. Why we chose this architecture (4:00–6:00)

Our first design decision was to keep a local browser interface and a Python server. Evaluators can open the Windows package and run it on their own laptop. Standard can read the saved sources offline. Opening a public URL or calling a hosted model still needs internet access. This makes the local app useful for rehearsal as well as evaluation, even if classroom Wi-Fi is unreliable.

Second, we check local evidence first. The Apollo example has a clear answer in the reference library, so a model call would add latency without helping that check. When the available material does not settle the first statement, ReAct can use the tools to look for published reviews. The trade-off is that ReAct spends its time on one candidate and does not review the rest of the article in the same run.

Third, we limit the agent to two retrieval actions per claim. This bounds the number of searches or reads and makes it possible to see what happened in a short trace. A small budget can also cause the agent to stop before reaching decisive evidence. We allow Unverified in that case. If it does issue a decisive verdict, it must cite a source registered by the controller and quote an eligible passage. The application checks both before it displays the verdict.

## Slide 5. Changing one year changes the verdict (6:00–8:00)

Lecture Four introduced embeddings and cosine similarity. In our implementation, an embedding represents a sentence as a vector. Once the two vectors are normalized, the dot product tells us how close their directions are. We use that score to order the archive candidates that BM25 retrieved. The score appears on the archived source so the reader can see what the comparison is based on.

Consider the two Prince and Nike inputs. In one, Prince put money into Nike in 1971. In the other, the year is 1972. Both retrieve the same archived statement about an investment in 1971. The first is close in wording and meaning at 0.89. The dates agree, and the local entailment model finds that each statement implies the other. That lets the checker apply the archived Contradicted label to the 1971 paraphrase.

The 1972 input is still close at 0.84. However, the archived article addressed a different year. The date check prevents that label from transferring. The app keeps the review as a related source and returns Unverified. If you look at the two scores first, both seem strong. Then look at the one detail that changed. That is the difference between retrieving a relevant record and deciding whether its evidence applies to the submitted claim.

## Slide 6. ReAct uses each tool result to plan (8:00–10:00)

ReAct connects the model's choice to observations from actual tools. In Lecture Twenty-Two, we saw the cycle of reasoning, acting, and observing. Here, Gemini gets an unresolved claim and the available tools. It can choose to search for reviews, read an already registered review, or finish. Python checks the arguments and calls the selected tool. If a search finds a review, its observation includes a source identifier. The model can then choose to read that source or finish with the evidence it has.

Lectures Eighteen and Nineteen introduced structured outputs and tool calls. Our finish tool uses a schema that expects a verdict, an explanation, and citations. A citation contains a source identifier and an exact quote. The controller verifies that the identifier belongs to a retrieved source and checks that the quote appears in an eligible passage. A valid quote gives the reader something concrete to inspect in the publisher's article.

You will see this in the Texas example. The search returns a FactCheck.org review. The next action reads that review, and the final action points to a passage about the primary cause of the outage. We can follow those actions in the report. The training replay uses saved decisions for the same sequence. The video also includes a separate result from a real Gemini call.

## Slide 7. Demo of the working agent (10:00–16:00)

The recording starts with the Windows launch steps. Then watch how the report changes between the two Apollo dates, what happens when a link fails, and how a single year changes the archive match. At the end, look for the three Gemini actions and the quotation that passed validation.

*Play the 5-minute-10-second MP4. Keep audio on. The narration and captions carry the walkthrough.*

*After the video, switch to the prepared browser tab. Click Check claims for Moon landing, 1969 and point to the verdict and its NASA source.*

Here is the same report running locally. Standard shows the original statement, the verdict, and the source in one place.

## Slide 8. How we used Codex to build the agent (16:00–18:00)

We gave Codex a specific change to make. For the Gemini work, the request was to add a Gemini adapter to the existing ReAct controller and keep Standard and Training replay working. The code separates article extraction, claim checking, the ReAct controller, and the provider adapter. For example, Gemini-specific responses live in `gemini_react.py`, while the shared controller owns tool execution and decides which citations are eligible. That structure let us test the new provider while keeping the evidence rules in one place.

An early real rehearsal exposed a problem. Gemini searched twice and found the same review, then tried to finish without reading the article. We used the trace to narrow the tool choices. When a search finds a lead and one retrieval action remains, the model can read a registered review or finish with what it has. This gives it a chance to get an eligible passage within the same budget.

We verified the change at several levels. We tested malformed tool calls and citations with missing source IDs or altered quotes. We exercised the link failure path in the browser. Then we sent the public Texas claim to Gemini and checked the returned trace and quotation. The real run searched, read the review, and finished with a quote that passed the check. The model-enabled package passed 48 automated tests. Codex also helped draft these slides, which we checked against the working app, its test results, and the course materials.

## Slide 9. Results and next steps (18:00–20:00)

We tested 25 statements in a small offline diagnostic. Twenty had decisive reference labels. On those, the current system resolved twelve correctly and returned Unverified for eight. It also abstained on all five cases that were expected to remain unresolved. Without the entailment model, eleven of the twenty were resolved. This diagnostic includes curated examples and claims based on records already in the archive. Its value is in showing what the current pipeline can and cannot resolve on those examples.

The next experiment is to build a held-out set of newer claims and record an independent label and evidence passage for each. We would measure how often the system finds eligible evidence, how often it returns Unverified, and how often it makes an incorrect decisive judgment. We would keep this version as a baseline and change one retrieval choice at a time. That would show whether a second retrieval source actually improves coverage without increasing wrong verdicts. Better coverage would matter especially for more recent news, where our saved sources are limited.

The practical idea is to make each verdict traceable. When you use the app, you can read the exact claim, see the relevant tool actions when a model was needed, and open the evidence for yourself. Thank you. We can take questions.
