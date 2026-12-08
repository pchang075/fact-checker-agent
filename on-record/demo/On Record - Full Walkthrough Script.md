# On Record

A ReAct Agent for Evidence-Based News Verification

The Windows chapter uses English diagrams and a simulated cursor. The browser chapter records the real app. The final chapter shows a saved real Gemini result. Narration uses synthesized English speech.

## 0:00 Extract the Windows package

**On screen**  English Windows launch guide. Right-click On Record - Newsprint.zip, select Extract All, then select Extract.

This is On Record, a ReAct agent for evidence-based news verification. On Windows, start with Python three point ten or newer and the On Record Newsprint zip. Right-click the zip and choose Extract All. In the next window, select Extract. Open the extracted folder and then open the On Record folder inside.

## 0:25 Launch On Record

**On screen**  Use Launch On Record.cmd inside the extracted folder. Keep its window open. Install Optional Models.cmd is needed once for the two local models.

Double-click Launch On Record dot C M D. Keep its window open while you use the checker. The launcher opens the browser. If no tab opens, copy the local address printed in the launcher window into your browser. Standard and Training replay work without an API key. To reproduce the optional similarity example on a new computer, run Install Optional Models dot C M D once, then restart On Record.

## 0:56 Check two claims in Standard

**On screen**  Select the 1969 example, add a second sentence with 1972, submit once, then point to both verdicts and the NASA source.

I’ll start in Standard, with online search off. I choose the Moon landing example and add a second sentence, changing only the year. One click checks both statements. The report marks 1969 Supported and 1972 Contradicted. Both sentences describe the same mission, so both would be good search matches. What settles the disagreement is the landing date in the NASA source, July twentieth, nineteen sixty-nine.

## 1:30 Read a public NASA article

**On screen**  Choose Article link, load NASA article link, submit the public page, inspect its fetched title and the coverage count.

For a full article, I switch to Article link. This example fills in a public NASA history page. With Search online off, the reader still downloads that URL. The checkbox controls additional evidence searches. After I click Check claims, the fetched title appears above the findings. The count shows how many candidate statements were reviewed. For a long article, I can submit another passage separately.

## 2:02 Recover from an unreadable link

**On screen**  Submit an unavailable public hostname, read the actual article error, click Paste article text, paste a recoverable claim and submit.

Here I’ll use a deliberately unavailable hostname to show what happens when a page cannot be read. The checker stops and explains the problem. I click Paste article text, enter the passage directly, and submit it. The recovered statement now has a verdict and a source. The article link tab still holds the address I tried, so I can return and correct it.

## 2:35 Inspect a semantic archive match

**On screen**  Load Prince and Nike. Inspect the 1971 result, the actual archived statement and similarity. Return to the editor, change the final year to 1972, resubmit and compare.

The Prince and Nike example applies cosine similarity from Lecture Four. B M twenty five first finds archive candidates. Then we compare their sentence embeddings. The 1971 wording scores zero point eight nine against the archived claim. The matching year and the entailment check let us apply the historical verdict. I change the year to 1972 and submit again. The same archived claim still scores zero point eight four. Because the years differ, the app keeps the review as a related source and returns Unverified.

## 3:24 Follow the offline agent replay

**On screen**  Open Analysis mode, choose Training replay, run the fixed Texas claim, inspect the simulation label, three tool actions and the FactCheck.org source.

This scene follows the ReAct loop from Lecture Twenty-Two. The three steps are reason, act, and observe. In Training replay, the decisions are scripted. The controller searches for fact-checks and returns the search result as an observation. The next action reads the registered Fact Check dot org review. The final action submits a verdict and a citation. The report marks the claim Contradicted and labels the tool steps as simulated.

## 4:04 Find Gemini configuration and consent

**On screen**  Choose ReAct with Gemini, open the Gemini settings panel and point to the empty password field and verification button; show the search and per-request consent controls.

To use a live model, I select ReAct with Gemini and open Gemini settings. A user enters their own key here and chooses Test and use key. The app keeps an accepted key in local server memory for the session. For an actual check, enable Search online and grant permission for that request. One click then lets the model choose its next tool. This setup screen shows where those choices are made.

## 4:38 Read a real Gemini result

**On screen**  Show the saved real Texas Gemini report, with the cursor pointing to search, read, finish, and the cited passage.

This is the saved result of a real Gemini request. It searched, chose a review, and read it. Lectures Eighteen and Nineteen cover structured outputs and tool calls. Here the final action returns a verdict, an explanation, and citations with source identifiers and quotations. Python checks the identifier and the exact quote before returning Contradicted. The publisher link lets you read the passage in context.
