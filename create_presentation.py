import sys
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt

# Paths
output_pptx = Path('/Users/nachshonmamou/Downloads/פרויקט גמר 1_ סוכני/LiteratureReview_Nakashon_Daniel.pptx')

# Create presentation
prs = Presentation()

# Title slide
slide_layout = prs.slide_layouts[0]
slide = prs.slides.add_slide(slide_layout)
title = slide.shapes.title
subtitle = slide.placeholders[1]
title.text = "Neuromorphic Multimodal Drone Detection using Spiking Neural Networks"
subtitle.text = "Literature Review Seminar\nNakashon Mamó, Daniel Shason"

# Helper to add bullet slide
def add_bullet_slide(title_text, bullet_lines):
    slide_layout = prs.slide_layouts[1]
    slide = prs.slides.add_slide(slide_layout)
    slide.shapes.title.text = title_text
    tf = slide.shapes.placeholders[1].text_frame
    for i, line in enumerate(bullet_lines):
        p = tf.add_paragraph() if i else tf.paragraphs[0]
        p.text = line
        p.level = 0
        p.font.size = Pt(18)
    return slide

# Introduction & Problem Statement (2 slides)
intro_bullets = [
    "Counter‑UAS challenge: detecting small, fast, autonomous UAVs in complex environments.",
    "Single‑modality systems suffer from blind spots – visual blur, RF silence, acoustic noise.",
    "Need for low‑power, low‑latency, robust detection across RF, acoustic, and event‑camera domains."
]
add_bullet_slide("Introduction & Problem Statement", intro_bullets)
# (Second slide could continue if needed – keep within 2 slides total)

# Project Objectives
obj_bullets = [
    "Develop a tri‑modal PLIF‑SNN that fuses RF, acoustic, and event‑camera data.",
    "Achieve ≥90 % detection accuracy with ≤5 % of the energy consumption of comparable ANN models.",
    "Validate on open multimodal UAV datasets and demonstrate on neuromorphic hardware (Loihi / Speck)."
]
add_bullet_slide("Project Objectives", obj_bullets)

# Literature Review – Modalities (3 slides)
# Event Camera
event_bullets = [
    "Key datasets: NeRDD, FRED, EV‑UAV – synchronized event + RGB recordings of UAVs.",
    "Open‑source libraries: snnTorch, SpikingJelly, Tonic, v2e for event encoding.",
    "Relevant works: PropellerSpikes (SNN for blade‑rate detection), ECCV 2024 NeRDD paper.",
    "Research gap: No SNN that fuses event data with other modalities in UAV detection."
]
add_bullet_slide("Event‑Camera (Vision) – Datasets & Works", event_bullets)

# Acoustic
audio_bullets = [
    "Datasets: DroneAudioDataset, Real‑Time Drone Acoustic Detection pipeline, SHD/SSC neuromorphic audio corpora.",
    "Open‑source tools: silicon cochlea/Gammatone filterbanks, spike encoders (Delta/Phase).",
    "Works: Gammatone‑based SNN for UAV acoustic signatures, audio‑only SNN classifiers.",
    "Research gap: Lack of cross‑modal blade‑rate phase‑locking between audio and event streams."
]
add_bullet_slide("Acoustic – Datasets & Works", audio_bullets)

# RF
rf_bullets = [
    "Datasets: RFUAV (35 UAV types, raw I/Q recordings), DroneRF (flight‑mode signatures).",
    "Relevant papers: RFI Detection with SNNs, SNN classification on Loihi 2.",
    "Open‑source processing: delta/threshold encoders for I/Q spectra.",
    "Research gap: Integration of RF modality into neuromorphic multimodal fusion is largely unexplored."
]
add_bullet_slide("RF – Datasets & Works", rf_bullets)

# Identified Research Gaps (single slide)
gap_bullets = [
    "1️⃣ Cross‑modal blade‑rate phase‑locking between audio & event streams.",
    "2️⃣ Tri‑modal (RF + Audio + Event) spiking fusion architecture – virtually absent in literature.",
    "3️⃣ Robustness to sensor dropout / jamming via homeostatic plasticity in SNNs."
]
add_bullet_slide("Research Gaps", gap_bullets)

# Proposed Methodology (optional brief)
method_bullets = [
    "Three PLIF‑SNN branches (RF, Audio, Event) with learnable membrane time‑constants.",
    "Spike‑level Coincidence Detection / Cross‑Modal Spiking Attention for blade‑rate synchronization.",
    "Dual‑head readout: UAV detection & type/flight‑mode diagnosis.",
    "Training: Surrogate gradient, data augmentation, modality‑dropout regularisation."
]
add_bullet_slide("Proposed Methodology (Brief)", method_bullets)

# Next Steps / Work Plan
next_bullets = [
    "Weeks 1‑3: Set up environment, train unimodal SNNs on each dataset.",
    "Weeks 4‑5: Build synchronized multimodal DataLoader (ΔT = 50 ms windows).",
    "Weeks 6‑8: Implement PLIF‑fusion architecture, run ablation studies (unimodal vs multimodal).",
    "Weeks 9‑10: Deploy prototype on Loihi 2 / SynSense Speck, measure energy (SynOps vs MACs).",
    "Weeks 11‑12: Prepare manuscript, final PPT, rehearse presentation."
]
add_bullet_slide("Next Steps / Timeline", next_bullets)

# Expected Contributions (single slide)
contrib_bullets = [
    "Novel cross‑modal blade‑rate synchronization layer for SNNs.",
    "First tri‑modal neuromorphic UAV detection benchmark.",
    "Demonstrated energy‑efficient detection on neuromorphic hardware.",
    "Open‑source implementation and synchronized dataset package."
]
add_bullet_slide("Expected Contributions & Impact", contrib_bullets)

# References (placeholder)
ref_slide_layout = prs.slide_layouts[5]  # Title only
ref_slide = prs.slides.add_slide(ref_slide_layout)
ref_slide.shapes.title.text = "References"
# Add a text box with placeholder citations
left = Inches(0.5)
top = Inches(1.0)
width = Inches(9)
height = Inches(5)
textbox = ref_slide.shapes.add_textbox(left, top, width, height)
tf = textbox.text_frame
ref_text = "[1] Magrini et al., ‘Neuromorphic Drone Detection’, ECCV 2024.\n[2] KTH Royal Institute of Technology, ‘PropellerSpikes’, IEEE.\n[3] Kitoweeknd, ‘RFUAV’ dataset, 2025.\n[4] Sara Alemadi, ‘DroneAudioDataset’, 2023.\n[5] Chen Yichen, ‘EV‑UAV’, 2024."
for line in ref_text.split('\n'):
    p = tf.add_paragraph()
    p.text = line
    p.font.size = Pt(14)

# Save presentation
prs.save(output_pptx)
print(f'Presentation saved to {output_pptx}')
