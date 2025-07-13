# Context of my bsc thesis
this includes the context of my bachelor thesis in dl/ml for the use of LLMs. 

## primary information
title: Probing Layer-wise Alignment Depth in Multimodal Transformers

abstract: Multimodal transformers typically use separate encoders for different modalities—such as vision and language—before integrating them via cross-attention. However, it remains unclear at what layer depth this alignment between modalities is most effective. In this work, we investigate two-stream multimodal transformers to identify where cross-modal alignment emerges and how it influences performance on alignment-sensitive tasks. We systematically insert cross-attention modules at various depths and evaluate the resulting models on tasks such as image-text retrieval and referring expression comprehension. As there are indicates that alignment is not purely architectural but also data-driven, understanding the alignment depth may help optimize model efficiency, improve task performance, and reduce unnecessary complexity by targeting fusion where it matters most. These findings offer new insights into the interplay between model design and dataset characteristics, pointing toward more adaptable and efficient multimodal architectures. 


## idea: 
Idea 1: Depth of alignment — where exactly does alignment between modalities happen in a multimodal model? Is it the deeper co-attention layers doing the heavy lifting, or the shallower ones?

    Might a middle ground actually perform better?

    One way to test this: swap co-attention heads between deep and shallow layers and compare performance.

    Use benchmarks like vanilla ViLBERT (full co-attention stack) as a baseline.


    