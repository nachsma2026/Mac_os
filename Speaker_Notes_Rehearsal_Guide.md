# Speaker Notes & Rehearsal Guide (12–13 Minutes + Q&A, English Only)
**Presenters:** Nachshon Mamou (Slides 1–9, ~5:30) & Daniel Sasson (Slides 10–16, ~6:00)
**Total Scripted Presentation Time:** 12:05 (leaving 2:30 for Q&A inside the 15-minute slot)
**Advisors:** Prof. Shlomo Greenberg & Dr. Aviad Elyashar | **Room:** Katzir 003 (Tue 15/12/2026, 09:00–12:00)
**Reminder:** Speak freely from key visual cues; do NOT read continuously from tablets.

### Slide 1 [Nachshon | 00:00–00:35 (35s)]: Title Slide
Good morning everyone. I am Nachshon Mamou, and together with Daniel Sasson, supervised by Prof. Shlomo Greenberg and Dr. Aviad Elyashar, we present our capstone project on Drone Detection Using Event Cameras and Spiking Neural Networks, grounded in our literature survey across event vision, RF, and acoustics.

### Slide 2 [Nachshon | 00:35–01:20 (45s)]: Why Small Drone Detection Fails in Conventional Video
Our project is part of the department's broader counter-drone research, focusing specifically on detecting drones using event cameras and Spiking Neural Networks. Standard cameras struggle because small drones occupy only a few pixels, fly rapidly, and vanish at night, in sun glare, or in rain. Right now, we are at the initial stage of inspecting raw event-camera recordings and converting them into video via Metavision to analyze target motion and noise.

### Slide 3 [Nachshon | 01:20–02:15 (55s)]: Why SNN Architectures Fit Event Cameras for Drone Detection
Why pair event cameras specifically with Spiking Neural Networks? First, standard RGB cameras struggle at night and in sun glare, while dense frame networks waste compute on static sky. Second, an event camera does not output frames — it outputs sparse asynchronous spikes wherever brightness changes, and an SNN natively processes discrete spikes while keeping temporal state across events. Third, our literature survey also reviewed RF and acoustics, which face radio-silence or noise limits, reinforcing our focus on event vision plus SNN detection.

### Slide 4 [Nachshon | 02:15–02:55 (40s)]: Focused Objectives Within the Department's Counter-UAV Effort
Our project has four focused objectives: first, inspecting and preparing raw event-camera recordings starting with Metavision video conversion; second, building and evaluating an SNN drone detector for night, glare, and fast motion; third, optimizing algorithms, reducing false alarms, and auditing full compute cost with session holdout; and fourth, as a future optional direction, exploring extension toward drone classification.

### Slide 5 [Nachshon | 02:55–03:50 (55s)]: What Exists Today in Drone Detection — & Where It Fails [1-4, 7-9]
Let us start with a clear overview of what exists today before event cameras. Standard RGB detectors work well in clear daylight but blur and blind out at night or in glare [7, 8]. Meanwhile, RF and acoustic systems score high in closed corpora [2-4, 9], yet fail under RF silence or wind and background noise.

### Slide 6 [Nachshon | 03:50–04:45 (55s)]: What Exists Today in Event+SNN — & What Our Project Proposes [1, 5, 6, 9]
This slide makes the contrast crystal clear: today there are only two separate SNN attempts [5, 6] without unified comparison or full-system cost accounting [9]. Our project proposes starting from department recordings in Metavision and cleanly comparing representations and both SNN roles.

### Slide 7 [Nachshon | 04:45–05:10 (25s)]: Why Event Vision Beats Standard RGB in Adverse Conditions [7]
Here is visual proof from FRED [7] of why we use event cameras instead of standard RGB. At 84% curtain width on Standard RGB, the indoor drone vanishes into low contrast on the left, while severe solar glare on the right completely hides the drone inside the ground-truth box.

### Slide 8 [Nachshon | 05:10–05:30 (20s)]: Why Event Vision Beats Standard RGB in Adverse Conditions [7]
Sliding the divider to 50% shows exact pixel registration between the frame sensor and the event camera at the same timestamp.

### Slide 9 [Nachshon | 05:30–06:00 (30s)]: Event Reveal Across Indoor, Glare, Night & Rain [7]
Revealing the Event Camera at 14% recovers the hovering drone and rotors indoors, isolates the target inside solar glare, and extends to the Night Skyline and Rain Canopy scenes at the bottom — also showing rain clutter that our SNN preprocessing must filter out.

### Slide 10 [Daniel | 06:00–06:50 (50s)]: How Event Streams Are Packed for Networks & Rotor Clarity [1]
To understand the sensor basics: an event camera outputs asynchronous (x, y, t, p) events rather than frames. Magrini et al. [1] survey four ways to pack this stream for networks. Compressing into standard frames erases microsecond timing, whereas time slices and time surfaces preserve it for SNNs. Bottom left shows how DVS keeps rotating blades sharp.

### Slide 11 [Daniel | 06:50–07:35 (45s)]: Paired RGB–Event Benchmarks: FRED [7] vs. SkyEV [8] & Limits
What public data exists today to train and test models? FRED [7] offers over seven hours of densely annotated RGB and event trajectories across five drone models, rain, night, and sun glare. SkyEV [8] adds uncompressed recordings with camera ego-motion and tiny targets. Their limit is that both are vision-only without RF or audio, and each reflects its own capture setup.

### Slide 12 [Daniel | 07:35–08:25 (50s)]: How SNNs Filter Event Clutter & Two Open Roles [1, 4-6]
Why pair event cameras specifically with SNNs? On the right, an LIF neuron integrates coherent drone events past threshold to fire, while isolated rain spikes decay away. On the left is the open architectural question: Kirkland [5] used SNN as the core detector and Zheng [6] as a motion filter — and neither was compared cleanly with full-system compute cost and runtime.

### Slide 13 [Daniel | 08:25–09:15 (50s)]: Summary of All 9 Reviewed Studies [1-9] & Key Takeaways
This matrix synthesizes all nine reviewed studies side by side. Three takeaways directly shape our project: first, detection consistently beats classification in RF and acoustics, confirming detection as our primary goal; second, FRED and SkyEV anchor our event-vision tests; and third, compute cost must cover the full system, not one layer.

### Slide 14 [Daniel | 09:15–10:00 (45s)]: What Is Still Missing? 3 Open Gaps in the Literature [1-9]
Three clear research and technology gaps emerge from the literature: first, reliable detection of tiny drones in night, glare, and rain; second, timing-preserving event representations without session leakage; and third, comparing both SNN roles while measuring full-system compute cost.

### Slide 15 [Daniel | 10:00–10:50 (50s)]: How Our Project Directly Enters These Three Open Gaps
Here is how our project enters each of the three gaps directly: against Gap 1, we analyze department streams in Metavision and compare Event vs. RGB on FRED; against Gap 2, we test timing representations under strict session holdout; and against Gap 3, we compare both SNN roles and measure full-system compute cost.

### Slide 16 [Daniel | 10:50–11:35 (45s)]: From Metavision Data Analysis to SNN Detection Experiments
Our next steps follow four clear phases: first, finish converting and analyzing our event-camera recordings into video in Metavision Studio; second, prepare session-held-out loaders on department data and FRED while testing event representations; third, implement and benchmark our baseline SNN detector in PyTorch and SpikingJelly; and fourth, optimize false alarms and compute cost, with an initial look at classification only after detection is solid.

### Slide 17 [Both | 11:35–12:05 (30s)]: Verified Bibliography [1]-[9] & Questions
Thank you very much for listening. All nine references from our literature review are listed here. Daniel and I welcome your questions.

---
## High-Probability Seminar Q&A Preparation (Project-Focused & Grounded in [1]–[9])

**Q1: Why does your project focus on event cameras and SNNs rather than RF or acoustics?**
- RF methods [2, 3, 9] go blind when an autonomous drone flies in radio silence, and acoustic sensors [4] degrade with wind, ambient noise, and microphone/site changes. Event cameras work passively without RF emissions, handle night and glare far better than standard RGB [7], and naturally output asynchronous spikes that match SNN architectures [1, 5, 6].

**Q2: Why focus on drone detection first instead of jumping straight to drone classification?**
- Across our literature review, detection consistently scores higher than classification (`~99.7%` vs `88.4%` in RF [2]; `97.13%` vs `93.25%` in acoustics [4]). Reliably detecting tiny moving drones under night, glare, and rain with low false alarms is the foundational problem; once detection is solid, we aim to explore classification as a further extension.

**Q3: Why do you say SNNs fit event-camera data better than standard CNNs?**
- Standard CNNs require synchronous frames and repeatedly process static background sky, while frame accumulation erases microsecond timing [1]. An event camera produces sparse `(x, y, t, p)` spikes only when brightness changes, and an SNN natively processes discrete spikes and retains temporal state across events [5, 6].

**Q4: What is your current stage right now, and how do FRED [7] and SkyEV [8] fit in?**
- Right now we are analyzing raw event-camera recordings and converting them to video in Metavision Studio to understand drone signatures and clutter. Next, we will use department data alongside public paired benchmarks like `FRED` [7] (5 models, rain/night/HDR) and `SkyEV` [8] (camera ego-motion, tiny footprints) with strict session-held-out splits.

**Q5: Why do you emphasize holding out entire recording sessions and measuring full-pipeline cost?**
- Neighboring frames or windows from the same recording share identical lighting and background, so random splits cause data leakage. Similarly, Lu et al. [9] showed `41.9%` energy for the feature extractor alone — so we will measure preprocessing, encoding, latency, and inference together on matched hardware.