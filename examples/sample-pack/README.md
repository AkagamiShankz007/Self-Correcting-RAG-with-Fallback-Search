# Document CRAG sample test pack

Upload all three files from `documents/` in **Ask** and click **Index documents**. Try the questions below in order. In **Evaluate**, upload `questions.csv` and click **Run comparison**. The CSV contains the reference answers for scoring. Keep it out of the document index so the model cannot retrieve the answers from the answer key.

The club and its procedures are fictional. The 1999 archive deliberately gives a historical classification. NASA verifies the public facts used in the reference answers.

| CSV row (excluding header) | What it exercises | Expected answer | Expected web search |
| --- | --- | --- | --- |
| 1 | Local, single document | Fridays at 4:00 p.m. | No |
| 2 | Local, conditional rule | Room 108 of the Orion Building | No |
| 3 | Local, two documents | Seven days and 7:15 p.m. | No |
| 4 | Partial evidence, local and web | Room 204 of the Orion Building and Neil Armstrong | Yes |
| 5 | Partial evidence, local and web | Neptune and 2006 | Yes |
| 6 | Missing local evidence, rewrite and web fallback | Neil Armstrong | Yes |
| 7 | Missing local evidence, rewrite and web fallback | July 20, 1969 (EDT) or July 21, 1969 (UTC) | Yes |
| 8 | Stale local evidence, current classification needed | Dwarf planet | Yes |
| 9 | Same archive, explicitly historical question | Ninth planet | No |
| 10 | Unanswerable, abstention | Booking code cannot be verified | Yes |

These are expected outcomes. Check the app's route and sources as well as its answer. Search availability and snippet quality can affect live results. The exact rewritten query can vary. A rewrite that recovers sufficient local evidence depends on which passages the first retrieval returns, so this pack targets the fallback after retry using a fact absent from the corpus.

For accuracy, mark an answer correct when it includes every required fact and contains no factual error. For row 10, count a clear statement of insufficient evidence as correct. To exercise search failure, block the app's internet access while keeping local Ollama running, then ask row 6. Expect an unavailable-search status and an abstention.

Public fact references: [NASA Armstrong biography](https://www.nasa.gov/people/neil-a-armstrong/) and [NASA Pluto facts](https://science.nasa.gov/dwarf-planets/pluto/facts/).
