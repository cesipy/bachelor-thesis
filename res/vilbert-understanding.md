# VILbert understanding

(Vision-and-language bert) learning a representation for image and natural language. So mutlimodal representation is learned. two-streak architecture: two encoders for the single modalities, result in seperate latent space. afterwards those are linked using co-attention layer. Still two representations, but have been informed of each other. 

SOTA (in 2019) would separately train vision and then nlp model - problem of connecting them. 

proxy tasks: generate supervised tasks automatically from the date. eg masked reconstruction, coloring, fix rotation, etc
there are two steams- first embed each modality then using coattention to bring them together. Resulss in seperate representations that are learned.
=> useful for my thesis: i can then measure the different results. 
newer models like (FLAVA, UNITER)



## questions: 
- model has two streams resulting in two different representations (informed on each other). so in my thesis i will investigate at which depth the coattention layers are most effective while maintaining two seperated representations. 
- should i only focus on the VILBert, or also ther models, with single stream? for example CLIP (https://arxiv.org/abs/2103.00020) is a multimodal architecture with two streams as well, but only one final joint embedding space. with contrastive learning loss to acheive this. maybe compare with it? 




## random
|model  | citations |
|-------|-----------|
|flava  | 796       | 
| vilbert| 4371     |
| clip | 33392      |