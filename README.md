# DSCMSGNet

Dynamic Spatio-temporal Coupling–Multi-Scale Graph Network for Surface Ozone Estimation and Mapping in Beijing.

DSCMSGNet integrates multi-source environmental predictors to estimate daily maximum 8-hour average surface ozone (MDA8 O₃) concentrations. This repository provides a reference implementation of the core model, comprising five components.

- **Multi-scale temporal encoder** — identifies dominant temporal periods through frequency-domain analysis and captures temporal dependencies using multi-head self-attention.
- **Cross-scale interaction (CSI)** — enables bidirectional information exchange between adjacent temporal scales.
- **Dynamic graph learning (DGL)** — constructs time-varying adjacency matrices from cross-scale temporal representations.
- **Spatiotemporal fusion** — integrates temporal features and graph-based spatial information through residual connections.
- **Decoder and output layer** — employs the MSGNet linear projection and temporal prediction layers to estimate daily MDA8 O₃ concentrations at individual nodes.
