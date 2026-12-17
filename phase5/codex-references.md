# Phase 5 codex references

References for the setup-dashboard computational codex, entries [1]–[17].
Each entry states its status: literature, declared convention, or Saul's
construction. DOIs verified 2026-12-16.

## [1] Unified weight w (Phase 02)

**Status:** Literature (dataset provenance) + declared convention (the w formula itself).

pre_z/post_z are FlyBrainLab prominence scores over hemibrain-derived connectivity; the signed tanh/log combination into w is this project's Phase 02 construction, with no literature precedent claimed.

- Lazar, A. A., Liu, T., Turkcan, M. K. & Zhou, Y. (2021). Accelerating with FlyBrainLab the discovery of the functional logic of the Drosophila brain in the connectomic era. eLife 10: e62362. DOI: 10.7554/eLife.62362
- Scheffer, L. K. et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9: e57443. DOI: 10.7554/eLife.57443

## [2] Resonator score S_post

**Status:** Literature (G) + Saul's construction (E_post, S_post).

G is the geometric-mean leg strength, in the spirit of Onnela et al.'s weighted-motif intensity on a 2-cycle. E_post and the conjunction S_post = G·E_post are Saul's construction: factors with precedents, conjunction without one.

- Onnela, J.-P., Saramäki, J., Kertész, J. & Kaski, K. (2005). Intensity and coherence of motifs in weighted complex networks. Physical Review E 71(6 Pt 2): 065103. DOI: 10.1103/PhysRevE.71.065103

## [3] Neuron equations (Izhikevich, regular-spiking)

**Status:** Literature.

Regular-spiking parameter set as in Izhikevich's canonical table.

- Izhikevich, E. M. (2003). Simple model of spiking neurons. IEEE Transactions on Neural Networks 14(6): 1569–1572. DOI: 10.1109/TNN.2003.820440
- Izhikevich, E. M. (2007). Dynamical Systems in Neuroscience: The Geometry of Excitability and Bursting. MIT Press. ISBN 978-0-262-09043-8. DOI: 10.7551/mitpress/2526.001.0001

## [4] Fast coupling

**Status:** Literature (transmitter labels) + declared convention (sign rule, gamma, tau_syn).

Transmitter classes from FlyWire/Codex annotation and EM-based transmitter prediction; FB4Y serotonergic on Wolff et al. evidence. The sign-by-source-class rule (incl. Glu inhibitory via GluCl), gamma sweep and tau_syn = 5 ms are declared conventions.

- Dorkenwald, S. et al.; FlyWire Consortium (2024). Neuronal wiring diagram of an adult brain. Nature 634(8032): 124–138. DOI: 10.1038/s41586-024-07558-y
- Schlegel, P. et al.; FlyWire Consortium (2024). Whole-brain annotation and multi-connectome cell typing of Drosophila. Nature 634(8032): 139–152. DOI: 10.1038/s41586-024-07686-5
- Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster. Cell 187(10): 2574–2594.e23. DOI: 10.1016/j.cell.2024.03.016
- Wolff, T., Eddison, M., Chen, N., Nern, A., Sundaramurthi, P., Sitaraman, D. & Rubin, G. M. (2025). Cell type-specific driver lines targeting the Drosophila central complex and their use to investigate neuropeptide expression and sleep regulation. eLife 14: RP104764. DOI: 10.7554/eLife.104764

## [5] Bump input (tonic drive)

**Status:** Literature (bump phenomenon) + declared convention (tonic drive).

Activity bumps / ring-attractor dynamics in the central complex are established; representing input as a fixed tonic Gaussian current is a declared simplification.

- Seelig, J. D. & Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. Nature 521(7551): 186–191. DOI: 10.1038/nature14446
- Kim, S. S., Rouault, H., Druckmann, S. & Jayaraman, V. (2017). Ring attractor dynamics in the Drosophila central brain. Science 356(6340): 849–853. DOI: 10.1126/science.aal4835

## [6] Monoamine tone m and b modulation

**Status:** Literature (Gs/cAMP/HCN pathway) + declared convention (tone-to-b mapping).

Monoamine GPCR -> cAMP modulation of HCN channels is established physiology; compressing it into tone m raising Izhikevich b, with tau_m = 250 ms and +0.2/spike, is this model's declared convention. Saturation of the effect: see [17].

- Robinson, R. B. & Siegelbaum, S. A. (2003). Hyperpolarization-activated cation currents: from molecules to physiological function. Annual Review of Physiology 65: 453–480. DOI: 10.1146/annurev.physiol.65.092101.142734

## [7] Firing rate and the activity gate

**Status:** Declared convention.

The 1 Hz activity gate is this project's convention to exclude quiet-trace coherence artefacts; no literature reference.

## [8] Coherence (per pair)

**Status:** Literature.

Welch averaged-periodogram spectral estimation; band/segment choices declared in the entry.

- Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms. IEEE Transactions on Audio and Electroacoustics 15(2): 70–73. DOI: 10.1109/TAU.1967.1161901

## [9] Spearman ρ and the shuffled control

**Status:** Literature (Spearman) + declared convention (shuffled control).

Rank correlation after Spearman; the off-diagonal permutation control is this project's declared null.

- Spearman, C. (1904). The proof and measurement of association between two things. American Journal of Psychology 15(1): 72–101. DOI: 10.2307/1412159

## [10] Coherence rank and standout fraction

**Status:** Declared convention.

Coherence rank / standout fraction are this project's descriptive summaries; no literature reference.

## [11] Regimes (per grid point)

**Status:** Declared convention.

Silent/locked/partial regime thresholds are this project's declared definitions (under revision at 417 scope); no literature reference.

## [12] f0 and Δf0 (perturbation readout)

**Status:** Literature (standard method).

FFT peak frequency is a standard spectral readout; window/band choices declared.

- Cooley, J. W. & Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier series. Mathematics of Computation 19(90): 297–301. DOI: 10.1090/S0025-5718-1965-0178586-1
- Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms. IEEE Transactions on Audio and Electroacoustics 15(2): 70–73. DOI: 10.1109/TAU.1967.1161901

## [13] Damping proxy and Δdamping (perturbation readout)

**Status:** Declared convention (standard quantity).

Autocorrelation 1/e decorrelation time is a standard quantity; its use as a damping proxy here is declared, not a fitted decay constant.

## [14] Perturbation protocol

**Status:** Declared convention + literature (genetic perturbation tools).

The episode/recurring protocol is this project's design, modelled on optogenetic excitation and conditional silencing (shibire^ts after Kitamoto).

- Kitamoto, T. (2001). Conditional modification of behavior in Drosophila by targeted expression of a temperature-sensitive shibire allele in defined neurons. Journal of Neurobiology 47(2): 81–92. DOI: 10.1002/neu.1018

## [15] PCI grid (perturbational complexity, simulation analogue)

**Status:** Literature + declared simulation analogue.

PCI after Casali et al., Lempel-Ziv phrase count after Lempel & Ziv, binary entropy after Shannon. Binarisation, ACh-only readout and pulse-instead-of-TMS are declared adaptations: a simulation analogue, not the clinical index.

- Casali, A. G. et al. (2013). A theoretically based index of consciousness independent of sensory processing and behavior. Science Translational Medicine 5(198): 198ra105. DOI: 10.1126/scitranslmed.3006294
- Lempel, A. & Ziv, J. (1976). On the complexity of finite sequences. IEEE Transactions on Information Theory 22(1): 75–81. DOI: 10.1109/TIT.1976.1055501
- Shannon, C. E. (1948). A mathematical theory of communication. Bell System Technical Journal 27(3): 379–423 (continued 27(4): 623–656). DOI: 10.1002/j.1538-7305.1948.tb01338.x

## [16] Inhibition (anesthetic) impact factor

**Status:** Literature (anesthetic pharmacology) + declared spec (Bruno, 2026-12-14).

General anesthetics act on specific transmitter-gated targets (Franks; Hemmings et al.); gaboxadol is a selective extrasynaptic GABA_A agonist (Wafford & Ebert). Per-class Emax values, normalised dose/EC50 and the ketamine assumption are declared, adjustable, per Bruno's spec.

- Hines, D. J., Kewin, A., Van De Poll, M., Anggono, V., Bademosi, A. T. & van Swinderen, B. (2024). Synapse-specific trapping of SNARE machinery proteins in the anesthetized Drosophila brain. Journal of Neuroscience 44(24): e0588232024. DOI: 10.1523/JNEUROSCI.0588-23.2024 (free full text: PMC11170680)
- Franks, N. P. (2008). General anaesthesia: from molecular targets to neuronal pathways of sleep and arousal. Nature Reviews Neuroscience 9(5): 370–386. DOI: 10.1038/nrn2372
- Hemmings, H. C. Jr et al. (2019). Towards a comprehensive understanding of anesthetic mechanisms of action: a decade of discovery. Trends in Pharmacological Sciences 40(7): 464–481. DOI: 10.1016/j.tips.2019.05.001
- Wafford, K. A. & Ebert, B. (2006). Gaboxadol — a new awakening in sleep. Current Opinion in Pharmacology 6(1): 30–36. DOI: 10.1016/j.coph.2005.10.004
- Platholi, J. & Hemmings, H. C. Jr (2022). Effects of general anesthetics on synaptic transmission and plasticity. Current Neuropharmacology 20(1): 27–54. DOI: 10.2174/1570159X19666210803105232
- Troup, M., Tainton-Heap, L. A. L. & van Swinderen, B. (2023). Neural ensemble fragmentation in the anesthetized Drosophila brain. Journal of Neuroscience 43(14): 2537–2551. DOI: 10.1523/JNEUROSCI.1657-22.2023
- Kottler, B. et al. (2013). A sleep/wake circuit controls isoflurane sensitivity in Drosophila. Current Biology 23(7): 594–598. DOI: 10.1016/j.cub.2013.02.021
- Cohen, D., Zalucki, O. H., van Swinderen, B. & Tsuchiya, N. (2016). Local versus global effects of isoflurane anesthesia on visual processing in the fly brain. eNeuro 3(4): ENEURO.0116-16.2016. DOI: 10.1523/ENEURO.0116-16.2016
- Zanos, P. & Gould, T. D. (2018). Mechanisms of ketamine action as an antidepressant. Molecular Psychiatry 23(4): 801–811. DOI: 10.1038/mp.2017.255
- Chvilicek, M. M., Titos, I. & Rothenfluh, A. (2020). The neurotransmitters involved in Drosophila alcohol-induced behaviors. Frontiers in Behavioral Neuroscience 14: 607700. DOI: 10.3389/fnbeh.2020.607700
- Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves. Journal of Physiology 40: iv–vii (Proceedings of the Physiological Society). DOI: 10.1113/jphysiol.1910.sp001386

## [17] Monoamine tone saturation (Hill/Langmuir occupancy)

**Status:** Literature (occupancy form) + declared calibration.

Saturating occupancy m/(1+m) is the Hill/Langmuir form; K = 1 in tone units (m = 1 at steady 20 Hz input) and the doubled delta_b scale are declared calibration choices.

- Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves. Journal of Physiology 40: iv–vii (Proceedings of the Physiological Society). DOI: 10.1113/jphysiol.1910.sp001386
- Langmuir, I. (1918). The adsorption of gases on plane surfaces of glass, mica and platinum. Journal of the American Chemical Society 40(9): 1361–1403. DOI: 10.1021/ja02242a004

## Consolidated reference list (deduplicated)

1. Lazar, A. A., Liu, T., Turkcan, M. K. & Zhou, Y. (2021). Accelerating with FlyBrainLab the discovery of the functional logic of the Drosophila brain in the connectomic era. eLife 10: e62362. DOI: 10.7554/eLife.62362
2. Scheffer, L. K. et al. (2020). A connectome and analysis of the adult Drosophila central brain. eLife 9: e57443. DOI: 10.7554/eLife.57443
3. Onnela, J.-P., Saramäki, J., Kertész, J. & Kaski, K. (2005). Intensity and coherence of motifs in weighted complex networks. Physical Review E 71(6 Pt 2): 065103. DOI: 10.1103/PhysRevE.71.065103
4. Izhikevich, E. M. (2003). Simple model of spiking neurons. IEEE Transactions on Neural Networks 14(6): 1569–1572. DOI: 10.1109/TNN.2003.820440
5. Izhikevich, E. M. (2007). Dynamical Systems in Neuroscience: The Geometry of Excitability and Bursting. MIT Press. ISBN 978-0-262-09043-8. DOI: 10.7551/mitpress/2526.001.0001
6. Dorkenwald, S. et al.; FlyWire Consortium (2024). Neuronal wiring diagram of an adult brain. Nature 634(8032): 124–138. DOI: 10.1038/s41586-024-07558-y
7. Schlegel, P. et al.; FlyWire Consortium (2024). Whole-brain annotation and multi-connectome cell typing of Drosophila. Nature 634(8032): 139–152. DOI: 10.1038/s41586-024-07686-5
8. Eckstein, N. et al. (2024). Neurotransmitter classification from electron microscopy images at synaptic sites in Drosophila melanogaster. Cell 187(10): 2574–2594.e23. DOI: 10.1016/j.cell.2024.03.016
9. Wolff, T., Eddison, M., Chen, N., Nern, A., Sundaramurthi, P., Sitaraman, D. & Rubin, G. M. (2025). Cell type-specific driver lines targeting the Drosophila central complex and their use to investigate neuropeptide expression and sleep regulation. eLife 14: RP104764. DOI: 10.7554/eLife.104764
10. Seelig, J. D. & Jayaraman, V. (2015). Neural dynamics for landmark orientation and angular path integration. Nature 521(7551): 186–191. DOI: 10.1038/nature14446
11. Kim, S. S., Rouault, H., Druckmann, S. & Jayaraman, V. (2017). Ring attractor dynamics in the Drosophila central brain. Science 356(6340): 849–853. DOI: 10.1126/science.aal4835
12. Robinson, R. B. & Siegelbaum, S. A. (2003). Hyperpolarization-activated cation currents: from molecules to physiological function. Annual Review of Physiology 65: 453–480. DOI: 10.1146/annurev.physiol.65.092101.142734
13. Welch, P. D. (1967). The use of fast Fourier transform for the estimation of power spectra: a method based on time averaging over short, modified periodograms. IEEE Transactions on Audio and Electroacoustics 15(2): 70–73. DOI: 10.1109/TAU.1967.1161901
14. Spearman, C. (1904). The proof and measurement of association between two things. American Journal of Psychology 15(1): 72–101. DOI: 10.2307/1412159
15. Cooley, J. W. & Tukey, J. W. (1965). An algorithm for the machine calculation of complex Fourier series. Mathematics of Computation 19(90): 297–301. DOI: 10.1090/S0025-5718-1965-0178586-1
16. Kitamoto, T. (2001). Conditional modification of behavior in Drosophila by targeted expression of a temperature-sensitive shibire allele in defined neurons. Journal of Neurobiology 47(2): 81–92. DOI: 10.1002/neu.1018
17. Casali, A. G. et al. (2013). A theoretically based index of consciousness independent of sensory processing and behavior. Science Translational Medicine 5(198): 198ra105. DOI: 10.1126/scitranslmed.3006294
18. Lempel, A. & Ziv, J. (1976). On the complexity of finite sequences. IEEE Transactions on Information Theory 22(1): 75–81. DOI: 10.1109/TIT.1976.1055501
19. Shannon, C. E. (1948). A mathematical theory of communication. Bell System Technical Journal 27(3): 379–423 (continued 27(4): 623–656). DOI: 10.1002/j.1538-7305.1948.tb01338.x
20. Franks, N. P. (2008). General anaesthesia: from molecular targets to neuronal pathways of sleep and arousal. Nature Reviews Neuroscience 9(5): 370–386. DOI: 10.1038/nrn2372
21. Hemmings, H. C. Jr et al. (2019). Towards a comprehensive understanding of anesthetic mechanisms of action: a decade of discovery. Trends in Pharmacological Sciences 40(7): 464–481. DOI: 10.1016/j.tips.2019.05.001
22. Wafford, K. A. & Ebert, B. (2006). Gaboxadol — a new awakening in sleep. Current Opinion in Pharmacology 6(1): 30–36. DOI: 10.1016/j.coph.2005.10.004
23. Hill, A. V. (1910). The possible effects of the aggregation of the molecules of haemoglobin on its dissociation curves. Journal of Physiology 40: iv–vii (Proceedings of the Physiological Society). DOI: 10.1113/jphysiol.1910.sp001386
24. Langmuir, I. (1918). The adsorption of gases on plane surfaces of glass, mica and platinum. Journal of the American Chemical Society 40(9): 1361–1403. DOI: 10.1021/ja02242a004
25. Platholi, J. & Hemmings, H. C. Jr (2022). Effects of general anesthetics on synaptic transmission and plasticity. Current Neuropharmacology 20(1): 27–54. DOI: 10.2174/1570159X19666210803105232
26. Troup, M., Tainton-Heap, L. A. L. & van Swinderen, B. (2023). Neural ensemble fragmentation in the anesthetized Drosophila brain. Journal of Neuroscience 43(14): 2537–2551. DOI: 10.1523/JNEUROSCI.1657-22.2023
27. Kottler, B. et al. (2013). A sleep/wake circuit controls isoflurane sensitivity in Drosophila. Current Biology 23(7): 594–598. DOI: 10.1016/j.cub.2013.02.021
28. Cohen, D., Zalucki, O. H., van Swinderen, B. & Tsuchiya, N. (2016). Local versus global effects of isoflurane anesthesia on visual processing in the fly brain. eNeuro 3(4): ENEURO.0116-16.2016. DOI: 10.1523/ENEURO.0116-16.2016
29. Zanos, P. & Gould, T. D. (2018). Mechanisms of ketamine action as an antidepressant. Molecular Psychiatry 23(4): 801–811. DOI: 10.1038/mp.2017.255
30. Chvilicek, M. M., Titos, I. & Rothenfluh, A. (2020). The neurotransmitters involved in Drosophila alcohol-induced behaviors. Frontiers in Behavioral Neuroscience 14: 607700. DOI: 10.3389/fnbeh.2020.607700
31. Hines, D. J., Kewin, A., Van De Poll, M., Anggono, V., Bademosi, A. T. & van Swinderen, B. (2024). Synapse-specific trapping of SNARE machinery proteins in the anesthetized Drosophila brain. Journal of Neuroscience 44(24): e0588232024. DOI: 10.1523/JNEUROSCI.0588-23.2024 (free full text: PMC11170680)

## Sedatives / anesthetics — reading list

Short list for Saul (added 2026-12-17), each verified; note states which dashboard assumption it bears on.

1. Hines, D. J., Kewin, A., Van De Poll, M., Anggono, V., Bademosi, A. T. & van Swinderen, B. (2024). Synapse-specific trapping of SNARE machinery proteins in the anesthetized Drosophila brain. Journal of Neuroscience 44(24): e0588232024. DOI: 10.1523/JNEUROSCI.0588-23.2024 (free full text: PMC11170680)
   Why read FIRST: Bruno's lab, most direct fly evidence for the per-class impact factor [16] — isoflurane impaired synaptopHluorin-reported release at excitatory cholinergic synapses with little/no effect at GABAergic/glutamatergic synapses, while MBON excitability (calcium reporter) was unaffected; presynaptic locus, synapses present but release impaired — exactly Bruno's "impact factor, not the weight" formulation.
2. Platholi, J. & Hemmings, H. C. Jr (2022). Effects of general anesthetics on synaptic transmission and plasticity. Current Neuropharmacology 20(1): 27–54. DOI: 10.2174/1570159X19666210803105232
   Why read: the direct source for "depress excitatory and/or enhance inhibitory transmission, agent-specific" — supports per-class impact factor [16], and warns the ACh-strong/Glu-GABA-weak split is compound-dependent, not universal.
3. Hemmings, H. C. Jr et al. (2019). Towards a comprehensive understanding of anesthetic mechanisms of action: a decade of discovery. Trends in Pharmacological Sciences 40(7): 464–481. DOI: 10.1016/j.tips.2019.05.001
   Why read: decade review of targets (GABA_A, NMDA, two-pore K+) and network mechanisms — background for compound presets in [16]. (Journal is Trends in Pharmacological Sciences, not Pharmacological Reviews.)
4. Franks, N. P. (2008). General anaesthesia: from molecular targets to neuronal pathways of sleep and arousal. Nature Reviews Neuroscience 9(5): 370–386. DOI: 10.1038/nrn2372
   Why read: classic targets-to-arousal-pathways framing; sleep/anesthesia overlap motivates onset/washout timing and the monoamine question.
5. Troup, M., Tainton-Heap, L. A. L. & van Swinderen, B. (2023). Neural ensemble fragmentation in the anesthetized Drosophila brain. Journal of Neuroscience 43(14): 2537–2551. DOI: 10.1523/JNEUROSCI.1657-22.2023
   Why read: Bruno's lab, whole-brain fly isoflurane imaging — ensembles fragment and lose diversity rather than silencing; the empirical target for PCI/population-rate behaviour under dose. (First author Troup, not Singh.)
6. Kottler, B. et al. (2013). A sleep/wake circuit controls isoflurane sensitivity in Drosophila. Current Biology 23(7): 594–598. DOI: 10.1016/j.cub.2013.02.021
   Why read: monoaminergic modulation of fan-shaped-body sleep neurons gates isoflurane sensitivity — directly bears on the "monoamine release spared" assumption and FB circuitry in this dataset.
7. Cohen, D., Zalucki, O. H., van Swinderen, B. & Tsuchiya, N. (2016). Local versus global effects of isoflurane anesthesia on visual processing in the fly brain. eNeuro 3(4): ENEURO.0116-16.2016. DOI: 10.1523/ENEURO.0116-16.2016
   Why read: fly LFP under isoflurane — central power/coherence fall, peripheral responses can rise; supports noise-scaling caution (background activity is suppressed centrally, not uniformly) and local-vs-global readout differences.
8. Wafford, K. A. & Ebert, B. (2006). Gaboxadol — a new awakening in sleep. Current Opinion in Pharmacology 6(1): 30–36. DOI: 10.1016/j.coph.2005.10.004
   Why read: gaboxadol as selective extrasynaptic delta-GABA_A agonist — grounds the opposite-mechanism preset (GABA impact up, ACh near normal).
9. Zanos, P. & Gould, T. D. (2018). Mechanisms of ketamine action as an antidepressant. Molecular Psychiatry 23(4): 801–811. DOI: 10.1038/mp.2017.255
   Why read: ketamine NMDA antagonism incl. GABAergic-interneuron disinhibition hypotheses — shows why the ketamine Glu-suppression preset is a declared assumption, not settled mechanism. (Journal is Molecular Psychiatry.)
10. Chvilicek, M. M., Titos, I. & Rothenfluh, A. (2020). The neurotransmitters involved in Drosophila alcohol-induced behaviors. Frontiers in Behavioral Neuroscience 14: 607700. DOI: 10.3389/fnbeh.2020.607700
   Why read: ethanol in fly across dopamine/octopamine/serotonin/glutamate/GABA/ACh — ethanol preset touches monoamine systems too, relevant to monoamine-spared and noise-scaling assumptions.
