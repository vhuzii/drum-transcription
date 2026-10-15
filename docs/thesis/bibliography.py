"""Bibliography entries (DSTU 8302:2015 style). Keys are cited as [[key]] in the text.

The list is numbered automatically in order of first citation.
Verify volume/page details against the original sources before submission.
"""

from __future__ import annotations

BIB: dict[str, str] = {
    "wu2018": (
        "Wu C.-W., Dittmar C., Southall C., Vogl R., Widmer G., Hockman J., Müller M., Lerch A. "
        "A Review of Automatic Drum Transcription. IEEE/ACM Transactions on Audio, Speech, "
        "and Language Processing. 2018. Vol. 26, No. 9. P. 1457–1483."
    ),
    "bello2005": (
        "Bello J. P., Daudet L., Abdallah S., Duxbury C., Davies M., Sandler M. B. "
        "A Tutorial on Onset Detection in Music Signals. IEEE Transactions on Speech "
        "and Audio Processing. 2005. Vol. 13, No. 5. P. 1035–1047."
    ),
    "paulus2009": (
        "Paulus J., Klapuri A. Drum Sound Detection in Polyphonic Music with Hidden Markov "
        "Models. EURASIP Journal on Audio, Speech, and Music Processing. 2009. Vol. 2009. "
        "Article 497292."
    ),
    "dittmar2014": (
        "Dittmar C., Gärtner D. Real-Time Transcription and Separation of Drum Recordings "
        "Based on NMF Decomposition. Proc. of the 17th International Conference on Digital "
        "Audio Effects (DAFx-14). Erlangen, 2014."
    ),
    "southall2017": (
        "Southall C., Stables R., Hockman J. Automatic Drum Transcription for Polyphonic "
        "Recordings Using Soft Attention Mechanisms and Convolutional Neural Networks. "
        "Proc. of the 18th International Society for Music Information Retrieval Conference "
        "(ISMIR). Suzhou, 2017."
    ),
    "vogl2017": (
        "Vogl R., Dorfer M., Widmer G., Knees P. Drum Transcription via Joint Beat and Drum "
        "Modeling Using Convolutional Recurrent Neural Networks. Proc. of the 18th ISMIR "
        "Conference. Suzhou, 2017."
    ),
    "vogl2018": (
        "Vogl R., Widmer G., Knees P. Towards Multi-Instrument Drum Transcription. "
        "Proc. of the 21st International Conference on Digital Audio Effects (DAFx-18). "
        "Aveiro, 2018."
    ),
    "hawthorne2018": (
        "Hawthorne C., Elsen E., Song J., Roberts A., Simon I., Raffel C., Engel J., Oore S., "
        "Eck D. Onsets and Frames: Dual-Objective Piano Transcription. Proc. of the 19th ISMIR "
        "Conference. Paris, 2018."
    ),
    "callender2020": (
        "Callender L., Hawthorne C., Engel J. Improving Perceptual Quality of Drum "
        "Transcription with the Expanded Groove MIDI Dataset. arXiv:2004.00188. 2020."
    ),
    "gillick2019": (
        "Gillick J., Roberts A., Engel J., Eck D., Bamman D. Learning to Groove with Inverse "
        "Sequence Transformations. Proc. of the 36th International Conference on Machine "
        "Learning (ICML). Long Beach, 2019."
    ),
    "gillet2006": (
        "Gillet O., Richard G. ENST-Drums: an Extensive Audio-Visual Database for Drum "
        "Signals Processing. Proc. of the 7th ISMIR Conference. Victoria, 2006."
    ),
    "southall_mdb": (
        "Southall C., Wu C.-W., Lerch A., Hockman J. MDB Drums — An Annotated Subset of "
        "MedleyDB for Automatic Drum Transcription. Late-Breaking/Demo Session, ISMIR. "
        "Suzhou, 2017."
    ),
    "egmd_web": (
        "Magenta. The Expanded Groove MIDI Dataset (E-GMD). URL: "
        "https://magenta.tensorflow.org/datasets/e-gmd (дата звернення: 29.09.2026)."
    ),
    "groove_web": (
        "Magenta. The Groove MIDI Dataset (GMD). URL: "
        "https://magenta.tensorflow.org/datasets/groove (дата звернення: 29.09.2026)."
    ),
    "raffel2014": (
        "Raffel C., McFee B., Humphrey E. J., Salamon J., Nieto O., Liang D., Ellis D. P. W. "
        "mir_eval: A Transparent Implementation of Common MIR Metrics. Proc. of the 15th ISMIR "
        "Conference. Taipei, 2014. P. 367–372."
    ),
    "davis1980": (
        "Davis S., Mermelstein P. Comparison of Parametric Representations for Monosyllabic "
        "Word Recognition in Continuously Spoken Sentences. IEEE Transactions on Acoustics, "
        "Speech, and Signal Processing. 1980. Vol. 28, No. 4. P. 357–366."
    ),
    "cho2014": (
        "Cho K., van Merriënboer B., Gulcehre C., Bahdanau D., Bougares F., Schwenk H., "
        "Bengio Y. Learning Phrase Representations using RNN Encoder–Decoder for Statistical "
        "Machine Translation. Proc. of EMNLP. Doha, 2014. P. 1724–1734."
    ),
    "ioffe2015": (
        "Ioffe S., Szegedy C. Batch Normalization: Accelerating Deep Network Training by "
        "Reducing Internal Covariate Shift. Proc. of the 32nd ICML. Lille, 2015. P. 448–456."
    ),
    "kingma2015": (
        "Kingma D. P., Ba J. Adam: A Method for Stochastic Optimization. "
        "Proc. of the 3rd International Conference on Learning Representations (ICLR). "
        "San Diego, 2015."
    ),
    "paszke2019": (
        "Paszke A., Gross S., Massa F. et al. PyTorch: An Imperative Style, High-Performance "
        "Deep Learning Library. Advances in Neural Information Processing Systems 32 "
        "(NeurIPS 2019). Vancouver, 2019. P. 8024–8035."
    ),
    "raffel_pm": (
        "Raffel C., Ellis D. P. W. Intuitive Analysis, Creation and Manipulation of MIDI Data "
        "with pretty_midi. Late-Breaking/Demo Session, ISMIR. Taipei, 2014."
    ),
    "gm1991": (
        "MIDI Manufacturers Association. General MIDI System Level 1 Specification. "
        "Los Angeles, 1991."
    ),
    "vaswani2017": (
        "Vaswani A., Shazeer N., Parmar N. et al. Attention Is All You Need. Advances in "
        "Neural Information Processing Systems 30 (NIPS 2017). Long Beach, 2017. P. 5998–6008."
    ),
    "dstu3008": (
        "ДСТУ 3008:2015. Інформація та документація. Звіти у сфері науки і техніки. "
        "Структура та правила оформлювання. Київ: ДП «УкрНДНЦ», 2016."
    ),
    "dstu8302": (
        "ДСТУ 8302:2015. Інформація та документація. Бібліографічне посилання. Загальні "
        "положення та правила складання. Київ: ДП «УкрНДНЦ», 2016."
    ),
}
