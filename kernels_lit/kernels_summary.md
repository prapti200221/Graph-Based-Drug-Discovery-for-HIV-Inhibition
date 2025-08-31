# Graph kernels state of the art and future challenges:

All graph kernels are approximations, we are doing some feature engineering on the graph. 
Most kernels can be represented as the R convolution kernel which is just the kernel between all of a graphs subgraphs. 
The book makes a distinction between labels and attributes, both for nodes and egdes. A label is always discrete and attributes can be continuous. Think of it as label being a Name, and attributes being all the characteristics.

There are **3 large groups**: 1. bag of structures 2. Information progagation 3. Extensions (to handle attributes) 4. Beyond R- convolution stuff (still unclear to me). 

**Important if we have discrete or categorical attributes, as we have, part 3 may have some complications according to WL-OA, but not sure. PROB NOT**

**TO DO: Check out message passing and propagation as well.**

## Bag of structures:

The more expressive the feature the more computationally intensive it is to compute. 
You can define a kernel on the nodes. These are useful as building blocks. 
There are also path based kernels and stuff like that super intensive to compute (shortest path and graphhopper), both computationally intensive.

### All node pairs kernel: 
The all node-pairs is defined as: $$k_N(G,G') = \sum_{v \in V}\sum_{v' \in V'} k_{\text{node}}(v,v')$$
Where $k_{\text{node}}$is any kernel defined over the attributes of the nodes. It could be fun to try implement this by hand if this is not on Grakel already. 

### Node histogram kernel: 
I don't understand it has a bit too much kernel theory behing but intuition is clear. Count nodes of each type for each graph and then similarity via dot product I think.
Why it is a kernel and all that stuff is beyond me. But the line above is correct.


## Information propagation (IP): 
These graphs aim to describe how information propagates across the graph. There are 2 important subbranches, we shall call them a) walks b) iterative label refinement. 
The special branch are random walks and things like that on a graph. Iterative label refinement is more interesting, WL framework is here. The labels get information from neighbors, very similar to GNN. 

### IP walks: 
Just a random walk based kernels and a million variants that aim to make it less computationally intensive.
Require some sophisticated math to make it work. Intuition is if graphs share many walks idk really...

#### Random walk:
_May investigate this one further but who knows._

### IP label refinement: 
Ok very intuitive. Imagine we have 2 nodes on different graphs. They have the same label H (hydrogen) so they are the same? Check the neighbors one is surrouded by O (oxigen) and the other is surrounded by F. So we create a new label HOO and HFF, we will then check the similarity across different hops using an all node pairs kernel (or histogram kernel) on these new labels. _These are the graphs that empirically give the best performance._

In math: $$l_V^(\text{new})(v) = f(l_V^{(\text{old})}(v),g ( \{l_V^{(\text{old})}(v') | v' \in N(v)\})   )$$
F is relu g is permutation invariant defined over the set and you have a GNN layer.
We will use different hops, so how do we aggregate the labels across the different hops?


_NOTE_: All node pairs and histogram kernels are key to understand these kernels.

**IMPORTANT:**
- WL framework
- Neighborhood hashing 
- Hadamard code kernel
These 3 seem to be doing pretty similar things so we just WL framework as it is the most famous one.


#### WL framework: 
U have the labels of a node and start hopping and in the end .
From the general framework above the g dissapears and the f is a hashing function. Hashing meaning assigning a unique identifier to every label (own), labels(neighbors) combination. 
We start at h=0 with the labels being the original graph labels and we move to as many hops as we need. 
In math: $$l_V^{(h+1)}(v) = f(l_V^{h}(v), \{l_V^{(\text{h})}(v') | v' \in N(v)\}   )$$

Then for a given original graph G we get sequences (0,h) of graphs that look like this. $$G_h := (V,E,l_V(.)^{(h)})$$ 

Then the WL kernel is defined as $K_{WL}^{(h)}(G,G') := \sum_{i=0}^h k_{\text{your choice}}(G_i,G_i')$

What is k? Well intuitively you now have all these labels and want to check if the graphs are similar or not by looking at the labels.  
So for each step (h) we build a dictionary $\Sigma^(h)$. The dictionary contains all the possible labels between the two graphs. Then we build a vector $\phi(G)$ containing the counts in a given graph ($G_h$) of all the possible labels. 
Then the kernel is the inner product(a notion of similarity) between the two vectors. 
$$k_{\text{subtree}}(G_h,G_h') = <\phi(G_h'),\phi(G_h)>$$
If we use this as the base kernel for the WL framework we get WL-subtree.

_NOTE 1:_ I think Grakel uses node histogram kernel here. 

_NOTE 2:_ Neighborhood hashing and hadamard code kernels are skipped as they contain very similar ideas.

#### Propagation kernels: Check it out

### Extensions: 
These extensions aim to include node and edge level attributes (continuous or otherwise).  
There are 3 methods here: 
- a) Subgraph matching kernel 
- b) Graph invariant kernels
- c) Hash graph kernels

a) relies on something I skipped so we skip
b) augment node only graph with a weight function that captures higher order graph structures.
c) discretize from real to some bins and average of ensemble of subgraphs

#### Graph invariant kernel framework
These kernels are bag of nodes kernel (can easily incorporate continuous attributes) with some weights(WL based similarity measures can be used). -> Theoretically more difficult but is kind of that.
$$k_{GI}(G,G') := \sum_{v \in V}\sum_{v' \in V'} A(v,v')k_{\text{node}}(v,v')$$
Where the $k_{\text{node}}$ handles the continuous node level attributes. Inside the A can be some sort of WL similarity measure. 

_Seems computationally intesive._

#### Hash graph kernels
We have a node with continuous attributes so all nodes are unique, then WL fails, well we discretize the continuous attributes into bins (hash) and apply WL. 

Let a hash function $H_i: R^d \rightarrow N$ so it discretizes the attributes into unique groups. From height to tall and short. This hash function is drawn from a finite family of hashing functions. 1-k.

The hash graph kernel (HGK): $$k_{HGK}(G, G') := \frac{1}{K}\sum_{i=1}^K k(H_i(G),H_i(G')) $$
The average is over hashing functions which are drawn uniformly. The kernel inside is WL so computing hashes on hashes here.

 HGK-WL and HGK-SP(shortest path). -> Traditionally used.


### Beyond R convolution kernel:
Before we have seen some graphs that have high dimensional feature maps, we end up overfitting as we have seen in our WL framework. Here there are **2 approaches: GNN and this**, so we kind of want to reduce the overfitting. There are 3 approaches in the graph literature: 
- Weighted decompostion 
- Optimal assignment
- Deep graph kernels, not implemented in grakel unfortunately.

**Tough to understand revise some more.**

#### Weighted decomposition: 
We have selectors and contexts. Selectors are simple comparisons, a la Dirac. And the context give a weight for the selectors.
It is just some weights, don't really understand and there are some typos that make it even more difficult to understand. Write more if we use this.

_Note:_ Dirac is 1-0 binary kernel one if whatever we pick is the same as the other 0 else. 

#### WL with optimal assigment.
From the book: k(G,G′) by comparing every substructure in graph G to every substructure in graph G′, they compare each substructure in G only to one substructure in G′. This requires learning an optimal assignment between substructures of G and G′ so as to maximise the resulting value of k(G, G′)

#### Core framework



# How to pick the kernel:
Advice from the book. Summarized in pictures from book.
Our dataset has both edge and vertex level attributes and they don't consider any of those cases which is hilarious.