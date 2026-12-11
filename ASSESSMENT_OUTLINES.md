# AQWise assessment outlines

## Approximately two-minute demo

| Time | On screen and narration |
| --- | --- |
| 0:00–0:15 | Open BIM Studio. Introduce the three AQWise-confirmed static signs and the dataset goal. |
| 0:15–0:35 | Show the optional condition choices and required consent. Explain what is saved and how a participant can stop. |
| 0:35–1:05 | On a genuine collection session, select a sign, show the mirrored tracking overlay and capture a sample. Demonstrate auto pause on hand loss or label change, then undo a genuine capture. |
| 1:05–1:25 | Show the assembled CSV and five session counts. Point out the class label, session ID and raw landmark columns. |
| 1:25–1:45 | If submitting the bonus, show the actual evaluation and explain the held-out session split. State the measured mean accuracy and point to one observed result. |
| 1:45–2:00 | Show live recognition using the trained model, then clear the prediction by removing your hand. Mention one limitation based on your checks. If skipping the bonus, spend this time on collection quality and limitations. |

Record the collection segment during a genuine session and combine it with the final
dataset view. Keep the camera framing and recording clear of faces, names and other
identifiable content. The assessment screen recording is separate from in-app data
collection.

## Assessment summary draft · maximum one page

**Project**  
Camera-Based Sign Language Dataset Collection  
**Candidate and date**  
[Add your name and submission date.]

**Approach**  
BIM Studio uses OpenCV and MediaPipe to track one hand and save 21 raw landmarks
with a user-selected label. The guided workflow separates recordings into five
sessions and saves consent and session metadata alongside the samples. The optional
Random Forest uses wrist-relative, scale-normalised features and evaluates each
session once as held-out data.

**Dataset and validation**  
[Enter the three AQWise-confirmed signs, sample counts and actual conditions. Summarise
the webcam and application checks you personally completed.]

**Observed challenge**  
[Describe one or two challenges actually observed while collecting or testing. Include
how you diagnosed each issue and what changed after your adjustment.]

**Bonus result, if completed**  
[Insert the real mean and per-session accuracy or a short summary of the range.
Mention an observed confusion or low-confidence case. State that the test measures
performance across sessions from one participant.]

**Next steps**  
[Choose one concrete improvement based on your observations and one way to test it.]