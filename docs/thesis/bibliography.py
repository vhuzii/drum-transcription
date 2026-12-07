"""Bibliography in the style of the faculty guidelines (appendix Г, ГОСТ 7.1).

Keys are cited in the text as [[key]] or [[key1, key2]]. The list is sorted
alphabetically (Cyrillic first, then Latin) and numbered in that order.
Check volume and page details against the originals before submission.
"""

from __future__ import annotations

BIB: dict[str, str] = {
    "lnu2023": (
        "Основні вимоги до написання та оформлення магістерських, дипломних і курсових "
        "робіт : методичні рекомендації / Львівський національний університет імені Івана "
        "Франка, факультет прикладної математики та інформатики. – Львів, 2023. – 28 с."
    ),
    "nikolskyi2015": (
        "Нікольський Ю.В. Системи штучного інтелекту : навчальний посібник / Ю.В. "
        "Нікольський, В.В. Пасічник, Ю.М. Щербина. – Львів : Магнолія-2006, 2015. – 279 с."
    ),
    "ableton": (
        "Ableton Live 12 Reference Manual. Converting Audio to MIDI [Electronic resource]. – "
        "Available from: https://www.ableton.com/en/live-manual/12/converting-audio-to-midi/ "
        "(дата звернення: 02.11.2026)."
    ),
    "adtlib": (
        "ADTLib: Automated Drum Transcription Library [Electronic resource] / C. Southall. – "
        "Available from: https://github.com/CarlSouthall/ADTLib (дата звернення: 02.11.2026)."
    ),
    "bello2005": (
        "Bello J.P. A Tutorial on Onset Detection in Music Signals / J.P. Bello, L. Daudet, "
        "S. Abdallah [et al.] // IEEE Transactions on Speech and Audio Processing. – 2005. – "
        "Vol. 13, No. 5. – P. 1035–1047."
    ),
    "callender2020": (
        "Callender L. Improving Perceptual Quality of Drum Transcription with the Expanded "
        "Groove MIDI Dataset / L. Callender, C. Hawthorne, J. Engel // arXiv preprint "
        "arXiv:2004.00188. – 2020."
    ),
    "cho2014": (
        "Cho K. Learning Phrase Representations using RNN Encoder–Decoder for Statistical "
        "Machine Translation / K. Cho, B. van Merriënboer, C. Gulcehre [et al.] // Proc. of the "
        "2014 Conference on Empirical Methods in Natural Language Processing (EMNLP). – Doha, "
        "2014. – P. 1724–1734."
    ),
    "davis1980": (
        "Davis S. Comparison of Parametric Representations for Monosyllabic Word Recognition "
        "in Continuously Spoken Sentences / S. Davis, P. Mermelstein // IEEE Transactions on "
        "Acoustics, Speech, and Signal Processing. – 1980. – Vol. 28, No. 4. – P. 357–366."
    ),
    "dittmar2014": (
        "Dittmar C. Real-Time Transcription and Separation of Drum Recordings Based on NMF "
        "Decomposition / C. Dittmar, D. Gärtner // Proc. of the 17th International Conference "
        "on Digital Audio Effects (DAFx-14). – Erlangen, 2014."
    ),
    "egmd_web": (
        "The Expanded Groove MIDI Dataset (E-GMD) [Electronic resource] / Magenta, Google. – "
        "Available from: https://magenta.tensorflow.org/datasets/e-gmd "
        "(дата звернення: 02.11.2026)."
    ),
    "gillet2006": (
        "Gillet O. ENST-Drums: an Extensive Audio-Visual Database for Drum Signals Processing "
        "/ O. Gillet, G. Richard // Proc. of the 7th International Conference on Music "
        "Information Retrieval (ISMIR 2006). – Victoria, 2006. – P. 156–159."
    ),
    "gillick2019": (
        "Gillick J. Learning to Groove with Inverse Sequence Transformations / J. Gillick, "
        "A. Roberts, J. Engel [et al.] // Proc. of the 36th International Conference on "
        "Machine Learning (ICML). – Long Beach, 2019. – P. 2269–2279."
    ),
    "gm1991": (
        "General MIDI System Level 1 Specification / MIDI Manufacturers Association. – "
        "Los Angeles, 1991."
    ),
    "goodfellow2016": (
        "Goodfellow I. Deep Learning / I. Goodfellow, Y. Bengio, A. Courville. – Cambridge : "
        "MIT Press, 2016."
    ),
    "harris2020": (
        "Harris C.R. Array Programming with NumPy / C.R. Harris, K.J. Millman, "
        "S.J. van der Walt [et al.] // Nature. – 2020. – Vol. 585. – P. 357–362."
    ),
    "hawthorne2018": (
        "Hawthorne C. Onsets and Frames: Dual-Objective Piano Transcription / C. Hawthorne, "
        "E. Elsen, J. Song [et al.] // Proc. of the 19th International Society for Music "
        "Information Retrieval Conference (ISMIR). – Paris, 2018. – P. 50–57."
    ),
    "hunter2007": (
        "Hunter J.D. Matplotlib: A 2D Graphics Environment / J.D. Hunter // Computing in "
        "Science & Engineering. – 2007. – Vol. 9, No. 3. – P. 90–95."
    ),
    "ioffe2015": (
        "Ioffe S. Batch Normalization: Accelerating Deep Network Training by Reducing "
        "Internal Covariate Shift / S. Ioffe, C. Szegedy // Proc. of the 32nd International "
        "Conference on Machine Learning (ICML). – Lille, 2015. – P. 448–456."
    ),
    "kingma2015": (
        "Kingma D.P. Adam: A Method for Stochastic Optimization / D.P. Kingma, J. Ba // "
        "Proc. of the 3rd International Conference on Learning Representations (ICLR). – "
        "San Diego, 2015."
    ),
    "lecun2015": (
        "LeCun Y. Deep Learning / Y. LeCun, Y. Bengio, G. Hinton // Nature. – 2015. – "
        "Vol. 521. – P. 436–444."
    ),
    "muller2021": (
        "Müller M. Fundamentals of Music Processing: Using Python and Jupyter Notebooks / "
        "M. Müller. – 2nd ed. – Cham : Springer, 2021."
    ),
    "paszke2019": (
        "Paszke A. PyTorch: An Imperative Style, High-Performance Deep Learning Library / "
        "A. Paszke, S. Gross, F. Massa [et al.] // Advances in Neural Information Processing "
        "Systems 32 (NeurIPS 2019). – Vancouver, 2019. – P. 8024–8035."
    ),
    "paulus2009": (
        "Paulus J. Drum Sound Detection in Polyphonic Music with Hidden Markov Models / "
        "J. Paulus, A. Klapuri // EURASIP Journal on Audio, Speech, and Music Processing. – "
        "2009. – Vol. 2009. – Article 497292."
    ),
    "raffel2014": (
        "Raffel C. mir_eval: A Transparent Implementation of Common MIR Metrics / C. Raffel, "
        "B. McFee, E.J. Humphrey [et al.] // Proc. of the 15th International Society for Music "
        "Information Retrieval Conference (ISMIR). – Taipei, 2014. – P. 367–372."
    ),
    "raffel_pm": (
        "Raffel C. Intuitive Analysis, Creation and Manipulation of MIDI Data with pretty_midi "
        "/ C. Raffel, D.P.W. Ellis // Late-Breaking/Demo Session of the 15th ISMIR Conference. "
        "– Taipei, 2014."
    ),
    "salamon2017": (
        "Salamon J. Deep Convolutional Neural Networks and Data Augmentation for Environmental "
        "Sound Classification / J. Salamon, J.P. Bello // IEEE Signal Processing Letters. – "
        "2017. – Vol. 24, No. 3. – P. 279–283."
    ),
    "schluter2014": (
        "Schlüter J. Improved Musical Onset Detection with Convolutional Neural Networks / "
        "J. Schlüter, S. Böck // Proc. of the IEEE International Conference on Acoustics, "
        "Speech and Signal Processing (ICASSP). – Florence, 2014. – P. 6979–6983."
    ),
    "shure_sm58": (
        "SM58 Vocal Microphone [Electronic resource] / Shure Incorporated. – Available from: "
        "https://www.shure.com/en-US/products/microphones/sm58 (дата звернення: 02.11.2026)."
    ),
    "southall2017": (
        "Southall C. Automatic Drum Transcription for Polyphonic Recordings Using Soft "
        "Attention Mechanisms and Convolutional Neural Networks / C. Southall, R. Stables, "
        "J. Hockman // Proc. of the 18th International Society for Music Information Retrieval "
        "Conference (ISMIR). – Suzhou, 2017. – P. 606–612."
    ),
    "southall_mdb": (
        "Southall C. MDB Drums – An Annotated Subset of MedleyDB for Automatic Drum "
        "Transcription / C. Southall, C.-W. Wu, A. Lerch, J. Hockman // Late-Breaking/Demo "
        "Session of the 18th ISMIR Conference. – Suzhou, 2017."
    ),
    "stevens1937": (
        "Stevens S.S. A Scale for the Measurement of the Psychological Magnitude Pitch / "
        "S.S. Stevens, J. Volkmann, E.B. Newman // The Journal of the Acoustical Society of "
        "America. – 1937. – Vol. 8, No. 3. – P. 185–190."
    ),
    "vogl2017": (
        "Vogl R. Drum Transcription via Joint Beat and Drum Modeling Using Convolutional "
        "Recurrent Neural Networks / R. Vogl, M. Dorfer, G. Widmer, P. Knees // Proc. of the "
        "18th International Society for Music Information Retrieval Conference (ISMIR). – "
        "Suzhou, 2017. – P. 150–157."
    ),
    "vogl2018": (
        "Vogl R. Towards Multi-Instrument Drum Transcription / R. Vogl, G. Widmer, P. Knees "
        "// Proc. of the 21st International Conference on Digital Audio Effects (DAFx-18). – "
        "Aveiro, 2018."
    ),
    "wu2018": (
        "Wu C.-W. A Review of Automatic Drum Transcription / C.-W. Wu, C. Dittmar, "
        "C. Southall [et al.] // IEEE/ACM Transactions on Audio, Speech, and Language "
        "Processing. – 2018. – Vol. 26, No. 9. – P. 1457–1483."
    ),
    "yang2022": (
        "Yang Y.-Y. TorchAudio: Building Blocks for Audio and Speech Processing / Y.-Y. Yang, "
        "M. Hira, Z. Ni [et al.] // Proc. of the IEEE International Conference on Acoustics, "
        "Speech and Signal Processing (ICASSP). – Singapore, 2022. – P. 6982–6986."
    ),
    "zehren2021": (
        "Zehren M. ADTOF: A Large Dataset of Non-Synthetic Music for Automatic Drum "
        "Transcription / M. Zehren, M. Alunno, P. Bientinesi // Proc. of the 22nd International "
        "Society for Music Information Retrieval Conference (ISMIR). – Online, 2021. – "
        "P. 818–824."
    ),
    "zhang2018": (
        "Zhang H. mixup: Beyond Empirical Risk Minimization / H. Zhang, M. Cisse, "
        "Y.N. Dauphin, D. Lopez-Paz // Proc. of the 6th International Conference on Learning "
        "Representations (ICLR). – Vancouver, 2018."
    ),
}
