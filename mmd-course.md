# Multimodal machine learning

## Lecture 1

*modality*: distinct form of representation to capture information. 
- zb: bach: visuell - fluide form, auditorisch - lautes rauschen, sensorisch: kälte
- jede modalität konvergiert im abstrakten zu einer semantischen bedeutung
![](markdown_res/2025-05-15-13-47-47.png)

*heterogene vs homogene modalities*: 
- homogen: sehr ähnliche representationen (zb stereopsis)
- heterogen: language und vision
- abstract modalities $\Rightarrow$ more homogeneous

- dimensionen von heterogenität: verschiedene dimensionen von modalitäten: 
    -![](markdown_res/2025-05-15-13-55-26.png)

*modality connections*: modalities können gemeinsam ein abstrakten konzept beschreiben => interconnected modality


*challenges in MMML*: 
a) representation: representationen für cross-modal interaktionen, get joint representation
    - ![](markdown_res/2025-05-15-14-14-48.png)

b) alignment: links elements between modalities, real task = representation. 
- implicit alighment using representation

c) reasoning: knowledge zusammenbringen durch mehrere inferenzschritte - durch multimodalität neue probleme lösen

d) generation: neue modalities generieren, roh, also möglichst sensornah. 
- ![](markdown_res/2025-05-15-14-21-38.png)

e) transference: knowledge transfer between modalities, transfer learning

f) quantification: verstsehen von heterogeneity. 

big picture: 
![](markdown_res/2025-05-15-14-19-21.png)


## Lecture 2 - representation

### Representation Fusion
Fuse representations from different modalities to create a joint representation.  
- separate representations werden reduziert

Können abstrakte homogene, aber auch raw heterogene modalitäten sein. 
- entweder werden raw heterogene modalitäten durch unimodale transformer zu abstrakten representationen transformiert  und dann fusioniert
- oder heterogene raw modalitäten direkt fusioniert und dann transformiert

#### fusion with abstract modalities (late fusion)
*given*: two unimodal datapoints $x_1, x_2$

*additive interaction*
calculate new joint representation by simply add them: 

$z_{mm} = w_0 + w_1x_1 + w_2+x_2 + \epsilon$, 

*multiplicative interaction*: 
$z_{mm} = w_0 + w_1x_1 + w_2+x_2 + w_3(x_1 \times x_2) + \epsilon$, 

where $w_1, w_2(,w_3)$ are learned, $w_0$ is bias and $\epsilon$ is error.

simplest fusion is additive fusion. for the multi-dimensional case: 

$z = w_1 x_1 + w_2 x_2 = W \cdot \begin{bmatrix} x_1 \\ x_2 \end{bmatrix}$

This can be extended to the more complex multiplicative fusion $z = w(x_1 \times x_2)$, or bilinear fusion: $z= w(x_1^T \cdot x_2)$

*tensor fusion*: combine additive and mutliplicative fusion

$z = W([x_1,  1]^T\cdot [x_2, 1])$

![](markdown_res/2025-05-15-14-53-33.png)

$\Rightarrow$ are computationally expensive, as number of weights grows exponentially with number of modalities.


*Approximation with low-rank*: to approximate this, use low-rank approximation, where we approximate the tensor by a sum of outer products of vectors.
**Note**: Outer product: $x_1 \cdot x_2^T$



#### fusion with raw modalities (early fusion)

instead of transforming raw modality to a more holistic representation and then perform fusion, we preform fusion with raw modalities. 

Channel exchange => two streams, continuosly exchange information between the two modalities.

It is not clear wheter this is better than late fusion. Is it really learning the additive fusion with nonlinear transformation?

As I understand it, ViLBERT is a middleground on the spectrum of each extrema. 

#### representation Coordination

Constraint for similarity in both representations in cross attention. 

coordination function $g(z_A, z_b)$ added to loss. 
eg. cosine similarity, is strongest constraint: 

$g(z_A, z_B) = \frac{z_A \cdot z_B}{|z_a|\cdot|z_B|}$

also canonical correlation analysis. 

CLIP uses infoNCE constrastive loss function in its loss function and minimizes it. 
![](markdown_res/2025-05-15-16-38-20.png)



#### representation fission

Lean new representation that reflects multimodal internal structure. 

![](markdown_res/2025-05-15-16-39-25.png)

Create new representations from different modalities, that show the internal structure such as data clustering, independent factors of variations, etc. 
- $ \#representations > \#modalities $

*information theory perspective*:
$H(X)=- \sum_{x\in X}p(x)logp(x)$

=> maximize the mutual information $I(X;Y) = D_{KL}(P(X,Y) || P(X)P(Y))$

![](markdown_res/2025-05-15-16-53-17.png)


## Lecture 3 - alignment
identifying cross-modal correspondences and identities between different modalities. Either explicit alignment, or representation + implicit alignment

more easily done in implicit alignment. The goal is to have a representation of the same structure in diferent modalities. This leads to implicit alignment

![](markdown_res/2025-05-21-11-17-41.png)

This is easily done with *early fusion*:
- concatenate raw data points from different modalities and input to self attention transformer. Transformer will hopefully extract the shared structure. 
- self-attention does nothing different than comparing each raw data feature to all the others. But this is computationally expensive. 

=> pair-wise cross-attention

![](markdown_res/2025-05-21-11-24-16.png)

Also graph theory and graphical representations are possible to lead to implicit alignment. This is also really expensive as you have to design the network on the graph; this is changing all the time => no static network. 


