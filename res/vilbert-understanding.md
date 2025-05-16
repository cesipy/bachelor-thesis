# VILbert understanding

(Vision-and-language bert) learning a representation for image and natural language. So mutlimodal representation is learned. two-streak architecture: two encoders for the single modalities, result in seperate latent space. afterwards those are linked using co-attention layer. Still two representations, but have been informed of each other. 

SOTA (in 2019) would separately train vision and then nlp model - problem of connecting them. 

proxy tasks: generate supervised tasks automatically from the date. eg masked reconstruction, coloring, fix rotation, etc
there are two steams- first embed each modality then using coattention to bring them together. Resulss in seperate representations that are learned.
=> useful for my thesis: i can then measure the different results. 
newer models like (FLAVA, UNITER)

´

## questions: 
- model has two streams resulting in two different representations (informed on each other). so in my thesis i will investigate at which depth the coattention layers are most effective while maintaining two seperated representations. 
- should i only focus on the VILBert, or also ther models, with single stream? for example CLIP (https://arxiv.org/abs/2103.00020) is a multimodal architecture with two streams as well, but only one final joint embedding space. with contrastive learning loss to acheive this. maybe compare with it? 

## email: 
Hello Prof. Rodriguez and Javier,

Sorry for the late response, but I had an injury that limited me in my academic pursuits. After researching the three recommended topics, I'm particularly interested in Topic 1 and partially in Topic 2 regarding depth of alignment in multimodal transformers.

I've been studying the ViLBERT architecture and find the research question about where alignment between modalities happens very interesting. I understand that ViLBERT uses two separate encoders with co-attention mechanisms that allow each stream to attend to information from the other modality. This results in two separate embeddings/representations that are informed by each other.

I noticed that more recent architectures like CLIP and UNITER use different approaches - either separate encoders with alignment only at the final layer, or single-stream architectures. For my thesis, should I focus exclusively on the two-stream approach of ViLBERT, or will these other architectural approaches be relevant for comparison?

Regarding Topic 1 specifically, I'd like to clarify the experimental approach. Would this be primarily an inference-time experiment where I swap trained co-attention heads between different depths to see which positions are most important? Or would it also involve training new configurations to test if a "middle ground" performs better?

I'm also quite interested in Topic 2 (comparing co-attention only vs hybrid approaches). Could you provide some insight into which topic would be more challenging? 

Could you confirm if my understanding of the project is correct? I look forward to discussing the next steps and preparing for the initial presentation.

Best,
Cedric




## random
|model  | citations |
|-------|-----------|
|flava  | 796       | 
| vilbert| 4371     |
| clip | 33392      |