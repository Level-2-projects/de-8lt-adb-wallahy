# UML diagrams and test cases

Everything in this folder was derived from `app.py` and `main.py` at commit `ebeb479`, not from a paper design. Open the PDF to read the diagrams with their explanations and the full test case table.

| File | What it is |
| --- | --- |
| [ExamGuard_UML_Diagrams_and_Test_Cases.pdf](ExamGuard_UML_Diagrams_and_Test_Cases.pdf) | The document: 5 diagrams, 58 test cases, how to run the suite |
| [ExamGuard_UML_Diagrams_and_Test_Cases.docx](ExamGuard_UML_Diagrams_and_Test_Cases.docx) | The same document in Word, if you need to edit it |
| [ExamGuard_UML_Diagrams_and_Test_Cases.md](ExamGuard_UML_Diagrams_and_Test_Cases.md) | The markdown source of the document |
| `ExamGuard_UseCase.png` / `.puml` | Figure 1, use case diagram and its PlantUML source |
| `ExamGuard_Class.png` / `.puml` | Figure 2, class and module diagram |
| `ExamGuard_Activity.png` / `.puml` | Figure 3, activity diagram of a monitored session |
| `ExamGuard_Sequence.png` / `.puml` | Figure 4, sequence diagram for one frame |
| `ExamGuard_HeadState.png` / `.puml` | Figure 5, state machine for one student's head tracking |

## Regenerate the images

The `.puml` files are the source of truth. With PlantUML installed:

```
plantuml -tpng -charset UTF-8 *.puml
```

## Rebuild the document

```
pandoc ExamGuard_UML_Diagrams_and_Test_Cases.md -o ExamGuard_UML_Diagrams_and_Test_Cases.docx --resource-path=.
```

The document was laid out in landscape A4; Word may ask to adjust the page setup if the copy you open was converted by another tool.

## Run the tests

From the repository root:

```
python -m pytest tests/ -v
```
