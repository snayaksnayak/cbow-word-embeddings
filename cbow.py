# python cbow.py > /dev/null
# is a good command. it stops print().
# so it runs too much faster than that with print().
# python cbow.py > ./a.txt
# this also works similarly,
# but saves output of all print() in file for inspection.


#this neural network has the capacity of
#several layers
#input of m features
#output of n features
#work in stochastic mode
#i.e. we back propagate error after each example input

import random
import matplotlib.pyplot as plt
import math
import pdb

#target variable should be a list

learning_rate = 0.01

#to predict sin(), we can't use relu
#in output layer neuron, because
#it always suppress negative values.
#moreover, since its output is always between 0 and 1
#the network can never learn negative sine values.

#ReLU is typically chosen
#only for hidden layer neurons,
#never for outer neurons.

#sop = sum of products = weighted_sum
def relu_func(sop):
    if sop > 0:
        return sop
    else:
        return 0

def relu_deriv(sop):
    if sop > 0:
        return 1
    else:
        return 0

#for sin() curve prediction,
#sigmoid is not so good, it gives values in [0, 1]
#since its output is always between 0 and 1
#the network can never learn negative sine values.
#and so can not be used in output neuron also.
#if sop < -709 or > 709, sigmoid() value becomes
#very high and float overflow happens, python stops!
def sigmoid_func(sop):
    return 1.0 / (1.0+math.exp(-1.0*sop))

def sigmoid_deriv(sop):
    #return sigmoid_func(sop)*(1.0-sigmoid_func(sop))
    s = sigmoid_func(sop)
    return s * (1.0 - s)

#for sin() curve prediction,
#tanh is better, it gives values in [-1, 1]
#and so can be used in output neuron
#as well as, network can learn negative values of sin()
def tanh_func(sop):
    return math.tanh(sop)

def tanh_deriv(sop):
    return 1 - math.tanh(sop)**2

#z and sop are same thing
def softmax_func(sop_list):
    #softmax= e^z_i / Sum all e^z_j

    e_power_z_list = []
    for sop in sop_list:
        e_power_z = math.exp(1.0*sop)
        e_power_z_list.append(e_power_z)

    sum_of_all_e_power_z = 0
    for e_power_z in e_power_z_list:
        sum_of_all_e_power_z = sum_of_all_e_power_z + e_power_z

    probability_output_list = []
    for e_power_z in e_power_z_list:
        probability_output = e_power_z / sum_of_all_e_power_z
        probability_output_list.append(probability_output)

    return probability_output_list


#always normalize input to neurons
'''
feature scaling is of two types:
normalization and standardization.

normalization:
-uses min and max values.
-new values are within [0,1] or [-1, +1]
-affected by outliers, so remove outliers first.
-Xnew=(X-Xmin)/(Xmax-Xmin)

standardization:
-uses mean and stddev values.
-new values are NOT within [0,1] or [-1, +1]
-less affected by outliers
-Xnew=(X-mean)/stddev
'''
#convert 0 to 6.28 to 0 to 1
def normalize_x_of_sin(x):
    normalized_x = (x-0)/(6.8-0) # (x-min)/(max-min)
    return normalized_x

def denormalize_x_of_sin(normalized_x):
    x = normalized_x*(6.8-0) + 0
    return x


'''
how error gets back propagated in neural network:

suppose we have
input->[hidden layer]->[output layer]->output

if we zoom it,
input->[(mul&sum)->(activation)]->[(mul&sum)->(activation)]->output

note that each () represents a mathematical function.

now let's think about error back propagation.
1. first we need to calculate error to be given to [output layer].
2. then [output layer] calculates error to be given to [hidden layer].
   and updates its weights.
3. then [hidden layer] calculates error to be given to actual inputs(this is absurd, so these errors are not used and ignored).
   and updates its weights.

to calculate error to be given to [output layer],
we add (loss function) and calculate loss
input->[(mul&sum)->(activation)]->[(mul&sum)->(activation)]->output->(loss function)->loss

1. now we calculate error for [output layer] as:
error for output layer = d(loss)/d(activation output)

2. now [output layer] calculates error to be given to [hidden layer]:
error for hidden layer = error for output layer * d(activation output)/d(sum of products) * d(sum of products)/d(input to output layer)
also [output layer] calculates weights to be adjusted:
weight adjustment for output layer = error for output layer * d(activation output)/d(sum of products) * d(sum of products)/d(weight of output layer)

3. now [hidden layer] calculates error to be given to actual inputs:
error for actual inputs = error for hidden layer * d(activation output)/d(sum of products) * d(sum of products)/d(input to hidden layer)
also [hidden layer] calculates weights to be adjusted:
weight adjustment for hidden layer = error for hidden layer * d(activation output)/d(sum of products) * d(sum of products)/d(weight of hidden layer)

this way error gets back propagated.

--------------------------

formulas of activation functions,
formulas of loss functions,
formulas of their derivatives for back propagation:

activation functions:
[z=sop]
1. sigmoid= 1 / (1+e^-z)
2. softmax= e^z_i / Sum all e^z_j
3. tanh= (e^z - e^-z) / (e^z + e^-z)
4. relu= z if z>0; 0 otherwise

d(activation output)/d(sum of products):
[z=sop]
1. d(sigmoid)/d(z)= sigmoid(z)*(1-sigmoid(z))
2. d(softmax)/d(z)= it is complicated
3. d(tanh)/d(z)= 1 - tanh^2(z)
4. d(relu)/d(z)= 1 if z>0; 0 otherwise

loss functions:
[y=actual/target]
[y'=predicted/activation output]
1. bce= -[y.log(y') + (1-y).log(1-y')]
2. cce= - Sum all y.log(y')
3. mse= (1/2)(y-y')^2

d(loss)/d(activation output):
[y=actual/target]
[y'=predicted/activation output]
1. d(bce)/d(y')= it is complicated
2. d(cce)/d(y')= it is complicated
3. d(mse)/d(y')= y'-y

now some interesting things:
[z=sop]
[y=actual/target]
[y'=predicted/activation output]
1. d(bce)/d(y') * d(sigmoid)/d(z) = y'-y
2. d(cce)/d(y') * d(softmax)/d(z) = y'_i - y_i
this is why we always use sigmoid-bce and softmax-cce combinations.

'''

#various valid configurations of output layer:
#------------------------

#1. binary classification,
#output neurons=1,
#activation=sigmoid,
#loss=bce(binary cross entropy)

#2. multiclass classification(only one class=1, rest all classes=0),
#output neurons=n,
#activation=softmax,
#loss=cce(categorical cross entropy)

#3. single regression,
#output neurons=1,
#activation=tanh
#loss=mse

#4. multiple regression,
#output neurons=n,
#activation=tanh
#loss=mse

#5. multilabel classification(multiple classes=1, other classes=0),
#output neurons=n,
#activation=sigmoid,
#loss=bce

#[relu is good for hidden layers only, not good for output layer]
#--------------------------

class neuron:
    def __init__(self, activation, kind):
        self.weight_list = []
        self.input_list = []
        self.output = 0
        self.sop = 0
        #we have to use sop in derivative of
        #activation function, not the output
        #which we get after applying activation.
        self.activation = activation
        self.kind = kind #'hidden' or 'outer'

    def __call__(self, input_list):
        #prepare input_list
        self.input_list = []
        self.input_list.append(1) #bias = 1*some_weight
        self.input_list.extend(input_list)

        #Activation Function    Recommended Initial Weight Range                                Why?
        #Sigmoid                Small, around [-1, 1] or smaller                                Prevents saturation (where gradients vanish)
        #Tanh                   Small, centered around 0, e.g. [-1, 1]                          Zero-centered, so works better with weights in [-1, 1]
        #ReLU                   [0, positive] or slightly negative allowed, but avoid zero      Too many zeros → dead neurons (especially if all weights are ≤ 0)

        #Activation     Init Range                                  Notes
        #Sigmoid        [-1, 1] or [-0.5, 0.5]                      Prevent saturation, If weights are too big: sigmoid(z) ≈ 1 or 0 (saturated), Derivative ≈ 0, Gradient vanishes → no learning
        #Tanh           [-1, 1]                                     Zero-centered helps
        #ReLU           positive, avoid all-zero or all-negative    Helps neurons activate, If weights are ≤ 0: Output is always zero → no gradient → dead neuron

        if len(self.weight_list) == 0:
            for i in range(len(self.input_list)):
                random_value = -0.5 + random.random() #random() gives all +ve, 0 to 1
                if random_value == 0:
                    random_value = 0.0001
                self.weight_list.append(random_value) #random_value in [-0.5, 0.5]

        print("   neuron ", id(self), " input_list ", [round(num, 4) for num in self.input_list], " weight_list ", [round(num, 4) for num in self.weight_list])

        #weighted sum
        weighted_sum = 0
        for input_i, weight_i in zip(self.input_list, self.weight_list):
            weighted_input = input_i*weight_i
            weighted_sum += weighted_input

        #save sop
        self.sop = weighted_sum

        #non linear
        if self.activation == 'softmax':
            #for softmax, layer computes softmax
            #so neuron shouldn't do anything
            output = weighted_sum
        #for tanh, relu and sigmoid, neuron computes output here
        elif self.activation == 'tanh':
            output = tanh_func(weighted_sum)
        elif self.activation == 'relu':
            output = relu_func(weighted_sum)
        elif self.activation == 'sigmoid':
            output = sigmoid_func(weighted_sum)

        self.output = output #save output
        return self.output

    def update_self(self, error_proportion):
        #first back prop error
        output_err_prop_list = [0]*(len(self.input_list)-1) #first one bias
        for i in range(1, len(self.input_list)): #first one bias
            if self.activation == 'softmax':
                #for self.activation == softmax,
                #always self.kind == 'outer'
                output_err_prop_list[i-1] = error_proportion*self.weight_list[i] #i is 1 here, 0 is for bias
                #we don't multiply softmax_deriv(self.sop) because
                #for outer layer neuron with softmax, error_proportion = d(cce)/d(y') * d(softmax)/d(z)
            elif self.activation == 'tanh':
                output_err_prop_list[i-1] = error_proportion*tanh_deriv(self.sop)*self.weight_list[i] #i is 1 here, 0 is for bias
            elif self.activation == 'relu':
                output_err_prop_list[i-1] = error_proportion*relu_deriv(self.sop)*self.weight_list[i] #i is 1 here, 0 is for bias
            elif self.activation == 'sigmoid':
                if self.kind == 'hidden':
                    output_err_prop_list[i-1] = error_proportion*sigmoid_deriv(self.sop)*self.weight_list[i] #i is 1 here, 0 is for bias
                elif self.kind == 'outer':
                    output_err_prop_list[i-1] = error_proportion*self.weight_list[i] #i is 1 here, 0 is for bias
                    #we don't multiply sigmoid_deriv(self.sop) because
                    #for outer layer neuron with sigmoid, error_proportion = d(bce)/d(y') * d(sigmoid)/d(z)

                #we put rhs value in i-1 of error propagation list
                #because error propagation list has one less number of values than weights
                #recall, first one is bias in weight list

        #then adjust own weights
        weight_adj_list = [0]*len(self.input_list)
        for i in range(len(self.input_list)):
            if self.activation == 'softmax':
                weight_adj_list[i] = error_proportion*self.input_list[i]
                #we don't multiply softmax_deriv(self.sop) because
                #for outer layer neuron with softmax, error_proportion = d(cce)/d(y') * d(softmax)/d(z)
            elif self.activation == 'tanh':
                weight_adj_list[i] = error_proportion*tanh_deriv(self.sop)*self.input_list[i]
            elif self.activation == 'relu':
                weight_adj_list[i] = error_proportion*relu_deriv(self.sop)*self.input_list[i]
            elif self.activation == 'sigmoid':
                if self.kind == 'hidden':
                    weight_adj_list[i] = error_proportion*sigmoid_deriv(self.sop)*self.input_list[i]
                elif self.kind == 'outer':
                    weight_adj_list[i] = error_proportion*self.input_list[i]
                    #we don't multiply sigmoid_deriv(self.sop) because
                    #for outer layer neuron with sigmoid, error_proportion = d(bce)/d(y') * d(sigmoid)/d(z)

            self.weight_list[i] = self.weight_list[i] - learning_rate*weight_adj_list[i] #update weight

        print("   neuron ", id(self), " output gradient ", [round(num, 4) for num in output_err_prop_list], " updated weight_list ", [round(num, 4) for num in self.weight_list])
        return output_err_prop_list

class layer:
    def __init__(self, num_neurons, activation, kind):
        self.neuron_list=[]
        for i in range(num_neurons):
            neuron_i = neuron(activation, kind) #create neuron
            self.neuron_list.append(neuron_i) #store neuron
        self.input_list = []
        self.output_list = []
        self.activation = activation
        self.kind = kind #'hidden' or 'outer'

    def __call__(self, input_list):
        self.input_list = input_list #save input
        print("  layer ", id(self), " input_list ", [round(num, 4) for num in self.input_list])
        #collect output from neurons
        output_list = []
        for i in range(len(self.neuron_list)):
            neuron_i = self.neuron_list[i] #find neuron
            output = neuron_i(input_list) #call neuron
            output_list.append(output) #append output
        #if activation is softmax
        #do softmax calculation
        #and update outputs
        if self.activation == 'softmax':
            #for softmax, layer computes here
            output_list = softmax_func(output_list)
        else:
            #for tanh, relu and sigmoid, neuron computes output
            #so layer shouldn't do anything
            pass

        self.output_list = output_list #save output
        return output_list

    def update_self(self, error_proportion_list):
        output_err_prop_list = [0]*len(self.input_list)
        print("  layer ", id(self), " input gradient ", [round(num, 4) for num in error_proportion_list])
        for i in range(len(self.neuron_list)):
            neuron_i = self.neuron_list[i] #find neuron
            output = neuron_i.update_self(error_proportion_list[i]) #call neuron
            for i in range(len(output)):
                output_err_prop_list[i] = output_err_prop_list[i] + output[i] #acumulate output
        return output_err_prop_list

class network:
    def __init__(self, num_neurons_in_each_layer_list):
        num_layers = len(num_neurons_in_each_layer_list) #find num layers
        self.layer_list=[]

        #check network validity
        #check hidden layers
        for i in range(num_layers-1):
            num_neurons_in_layer_i = num_neurons_in_each_layer_list[i][0]
            activation_in_layer_i = num_neurons_in_each_layer_list[i][1]
            if num_neurons_in_layer_i < 1:
                print("invalid number of neurons in hidden layer.")
            if ( (activation_in_layer_i == 'tanh')
                or (activation_in_layer_i == 'sigmoid')
                or (activation_in_layer_i == 'relu') ):
                pass
            else:
                print("invalid hidden layer activation function.")
        #check outer layer
        num_neurons_in_layer_i = num_neurons_in_each_layer_list[num_layers-1][0]
        activation_in_layer_i = num_neurons_in_each_layer_list[num_layers-1][1]
        if num_neurons_in_layer_i < 1:
            print("invalid number of neurons in outer layer.")
        if ( (activation_in_layer_i == 'tanh') #1 neuron case=single regression, N neuron case=multiple regression
            or (activation_in_layer_i == 'sigmoid') #1 neuron case=binary classification, N neuron case=multilabel classification
            or (activation_in_layer_i == 'softmax' #1 neuron case=invalid, N neuron case=multiclass classification
                and num_neurons_in_layer_i != 1) ):
            pass
        else:
            print("invalid outer layer activation function.")

        #init
        for i in range(num_layers):
            num_neurons_in_layer_i = num_neurons_in_each_layer_list[i][0]
            activation_in_layer_i = num_neurons_in_each_layer_list[i][1]
            if i != num_layers-1:
                layer_i = layer(num_neurons_in_layer_i, activation_in_layer_i, 'hidden') #create hidden layer
            else:
                layer_i = layer(num_neurons_in_layer_i, activation_in_layer_i, 'outer') #create outer layer
            self.layer_list.append(layer_i) #save it
        self.input_list = []
        self.output_list = []
        self.loss_func = None
        #decide loss function
        if num_neurons_in_each_layer_list[num_layers-1][1] == 'tanh':
            self.loss_func = 'mse'
        elif num_neurons_in_each_layer_list[num_layers-1][1] == 'sigmoid':
            self.loss_func = 'bce'
        elif num_neurons_in_each_layer_list[num_layers-1][1] == 'softmax':
            self.loss_func = 'cce'


    def __call__(self, input_list):
        self.input_list = input_list #save input
        #reuse output list as input list to next layer
        output_list = input_list
        print("")
        print(" network ", id(self), " input ", [round(num, 4) for num in input_list])
        for layer in self.layer_list:
            output_list = layer(output_list)
            print("  layer ", id(layer), " output ", [round(num, 4) for num in output_list])
        self.output_list = output_list #save output
        return output_list

    def update_self(self, target_list):
        print("")
        error_proportion_list = []

        for target, output in zip(target_list, self.output_list):
            if self.loss_func == 'mse':
                error_proportion = output - target
                #this is d(loss)/d(activation output)

                #error_proportion is nothing but error gradient

                #actually mean square error = (1/N)*(target - output)^2
                #but to make calculation simple, we replaced N with 2
                #anyway N is a constant and altering it won't make any harm.
                #further, mse can also be thought of as (1/2)*(output - target)^2.
                #this makes finding derivative easy while not changing value of mse.
                #in the derivative wrt output, we will not get the factor of -1.
                #also derivative will be (1/2)*2*(output - target),
                #which is simply output - target

                #our interest is to bring output equal to target step after step
                #and finally making error = 0

                #error function can't be simply output-target,
                #because it is linear and has no minima,
                #so error has to be a sqare function.

            elif self.loss_func == 'bce':
                #loss function is binary cross-entropy loss.
                #L= −[ y⋅log(y^​) + (1−y)⋅log(1−y^​) ]
                #note: when y=1, L= -y⋅log(y^​);
                #and when y=0, L= −(1−y)⋅log(1−y^​).

                #note that this is NOT d(loss)/d(activation output)
                #d(loss)/d(activation output) of bce is difficult one
                #but d(bce)/d(y') * d(sigmoid)/d(z) is easier, which is y'-y
                #so we set y'-y as error proportion and outer layer/neuron
                #takes care of not multiplying d(sigmoid)/d(z)
                #to this error proportion again inside their logic
                error_proportion = output - target

            elif self.loss_func == 'cce':
                #loss function is categorical cross-entropy loss.
                #loss= - Summation (y_i * log(y'_i))
                #where y_i is true probability or target.
                #and y'_i is the predicted probability or output.
                #note: only one term in Summation remains valid
                #where y_i = 1, rest all terms vanishes becoming 0.

                #note that this is NOT d(loss)/d(activation output)
                #d(loss)/d(activation output) of cce is difficult one
                #but d(cce)/d(y') * d(softmax)/d(z) is easier, which is y'-y
                #so we set y'-y as error proportion and outer layer/neuron
                #takes care of not multiplying d(softmax)/d(z)
                #to this error proportion again inside their logic

                #again note that d(cce)/d(y') * d(softmax)/d(z) = y'_i - y_i
                #which is always a list, because cce/softmax works on multiple outputs
                error_proportion = output - target

            error_proportion_list.append(error_proportion)

        print(" network ", id(self), " input gradient ", [round(num, 4) for num in error_proportion_list])

        for layer in reversed(self.layer_list):
            error_proportion_list = layer.update_self(error_proportion_list)
            print("  layer ", id(layer), " output gradient ", [round(num, 4) for num in error_proportion_list])


#============================================================


'''
cbow of word2vec
====
say our vocabulary has v tokens.
say we want n-dim vector for each.
then take neural network of [[n,tanh], [v,softmax]].
input layer is of v inputs.
hidden layer is of n neurons.
output layer is of v neurons.

using window size find context_words-target pairs.
say our vocabulary is: this is a good story for us.
now window size 1 means, 1 word to left of target,
and 1 word to right of target. 0 when not available.
["this", is]
[this, "is", a]
[is, "a", good]
...
[for, "us"]

now sort the vocabulary and give id to each token.
a, for, good, is, story, this, us.
1, 2,   3,    4,  5,     6,    7.

recall, input layer is of v inputs.
if we have to input "this", we will make 6th input as 1, rest all 0.
if we have to input "good", we will make 3rd input as 1, rest all 0.
this is one hot encoding.

but for [this, "is", a],
we have to input 'this' and 'a',
and our target is "is".
so what we do is, we make 6th and 1st input as 1, rest all 0.
and in our terget we make 4th output as 1, rest all zero.

note how we combined all our input at once.

our output neurons don't have activation function.
rather their output values will go to softmax function.
softmax converts all outputs within 0 and 1 and all sum up to 1.
it kind of gives us the probabilities for target words.
here we strive for maximizing probability of our target word.

loss function is cross entropy loss.
loss= - Summation (y_i * log(y'_i))
where y_i is true probability of word i.
which is 1 for target, 0 for others.
and y'_i is the predicted probability from softmax.

since y_i is 0 for all others than actual target,
loss= - (1 * log(softmax value for actual target))
rest all becomes 0 due to multiplication with 0.

using this loss, we backpropagate and train.
when we input all context_words-target pairs,
we finish 1 epoch. like this we run several epochs.

to make things faster we use negative sampling technique.
-in calculations between input layer and hidden layer,
except actual input words, rest many are 0s.
they multiply with weights to give only 0s.
we can skip them.
-in calculations between hidden and output layer,
we don't want to calculate softmax for all v outputs.
that will be very expensive calulation.
so, except target, select 20 more random non-target words,
and run softmax on these 21 words' outputs only.
it reduces computational cost.

finally we get optimized weights between input and hidden layer.
for each token we get n weights.
they are embeddings for that token.

so finally we got word embeddings.
'''


#=================================================


# --- Corpus and Vocabulary ---
corpus = "this is a good story for us".split()
vocab = sorted(list(set(corpus)))
vocab_size = len(vocab)
token2id = {token: i for i, token in enumerate(vocab)}
id2token = {i: token for token, i in token2id.items()}

# --- One-hot encoding ---
def one_hot(index, size):
    vec = [0] * size
    vec[index] = 1
    return vec

# --- Generate context-target pairs ---
window_size = 1 #this means, to left of target, 1 word, to right of target, 1 word
def generate_cbow_pairs(corpus, window_size):
    pairs = []
    for idx in range(len(corpus)):
        context = []
        target = corpus[idx]
        for offset in range(-window_size, window_size + 1):
            ctx_idx = idx + offset
            if offset == 0 or ctx_idx < 0 or ctx_idx >= len(corpus):
                continue
            context.append(corpus[ctx_idx])
        if context:
            pairs.append((context, target))
    return pairs

pairs = generate_cbow_pairs(corpus, window_size)


# --- Create the network ---
#CBOW:
#Input = vocab_size (one-hot)
#Hidden = embedding_dim
#Output = vocab_size (one-hot)
embedding_dim = 4
nn_architecture = [[embedding_dim,'tanh'], [vocab_size,'softmax']]
nn = network(nn_architecture)

# --- Training loop ---
epochs = 100
for epoch in range(epochs):
    print(f"\n====== EPOCH {epoch+1} ======\n")
    total_loss = 0
    for context_words, target_word in pairs:
        # Combine context one-hot vectors
        context_vectors = [one_hot(token2id[word], vocab_size) for word in context_words]
        print('context vectors',context_vectors)

        # Sum the one-hot vectors (CBOW)
        input_vector = [sum(values) for values in zip(*context_vectors)]  # element-wise sum
        print('input vector',input_vector)

        # Prepare target as one-hot
        target_vector = one_hot(token2id[target_word], vocab_size)
        print('target vector',target_vector)

        # Forward pass
        output = nn(input_vector)
        print('output',output)

        # Compute loss (MSE just for logging)
        sample_loss = sum((o - t) ** 2 for o, t in zip(output, target_vector)) / 2
        total_loss += sample_loss

        # Backward pass
        nn.update_self(target_vector)

    print(f"\nEPOCH {epoch+1} Loss: {round(total_loss, 4)}")

# --- Extract learned embeddings ---
# Embeddings are the weights from input to hidden layer (first layer)
embedding_matrix = []
hidden_layer = nn.layer_list[0]
for neuron_obj in hidden_layer.neuron_list:
    # Each neuron has weight_list: [bias_weight, w1, w2, ..., w_vocab_size]
    # Exclude bias (first weight)
    embedding_vector = neuron_obj.weight_list[1:]  # skip bias
    embedding_matrix.append(embedding_vector)
print(embedding_matrix)

# Transpose so that rows correspond to tokens
# Now embedding_matrix[i] gives embedding for token with ID = i
embedding_matrix_by_token = list(zip(*embedding_matrix))
print(embedding_matrix_by_token)

print("\n--- Final Word Embeddings ---")
for token, idx in token2id.items():
    embedding = [round(val, 4) for val in embedding_matrix_by_token[idx]]
    print(f"{token}: {embedding}")


#==============================================






