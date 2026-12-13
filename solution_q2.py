import numpy as np

#load in the data
data = np.loadtxt("Naive-Bayes-Classification-Data.csv", delimiter=',', skiprows=1, dtype=int)

#do the stratified split so its more even distribution for learning and testing
def stratified_split(data):
    y0 = data[data[:,2]==0]
    y1 = data[data[:,2]==1]
    #shuffle to prevent bias from original order (so its different each time)
    np.random.shuffle(y0)
    np.random.shuffle(y1)
    #70% train, 30% test, this does the 70% cutoff for each group
    split0 = int(len(y0)*0.7)
    split1 = int(len(y1)*0.7)

    train = np.concatenate((y0[:split0],y1[:split1]))
    test = np.concatenate((y0[split0:],y1[split1:]))
    return train,test

#2.1.1
#P(Y) = prior probabilities of diabetes (Y=1) and no diabetes (Y=0), p0 = P(Y=0), p1 = P(Y=1)
def prior_probs(train):
    p0 = np.sum(train[:,2]==0) / len(train)
    p1 = np.sum(train[:,2]==1)/len(train)
    return p0,p1

#2.1.2
#P(X1|Y) = the conditional probabilities of glucose levels given Y
def glucose_probs(train):
    y0 = train[train[:,2]==0]
    y1 = train[train[:,2]==1]
    glucose_levels = np.unique(train[:,0])#used unique so that theres no duplicates, gets all unique glucose levels from thew training data
    table=[]
    for x1 in glucose_levels:
        p0 = np.sum(y0[:,0]==x1)/len(y0)#count how many people there are w/ tht glu.level
        p1 = np.sum(y1[:,0]==x1)/len(y1)
        table.append([x1,p0,p1])#gluclose level and its 2 cond. probs.
    return np.array(table)

#2.1.3
#P(X2|Y) = the conditional probabilities of blood pressure levels given Y
def bp_probs(train):
    y0 = train[train[:,2]==0]
    y1 = train[train[:,2]==1]
    bp_levels = np.unique(train[:,1])
    table=[]
    for x2 in bp_levels:
        p0 = np.sum(y0[:,1]==x2)/len(y0)#count how many people there are w/ tht glu.level
        p1 = np.sum(y1[:,1]==x2)/len(y1)
        table.append([x2,p0,p1])#blood pressure levels and tis 2 cond. probs.
    return np.array(table)

#2.2.1
#Inference by enumeration, answer the inference query P(Y|X1,X2)
def inference(x1,x2,p0,p1,glucose_table,bp_table):
    glucose = glucose_table[glucose_table[:,0]==x1]
    bp = bp_table[bp_table[:,0]==x2]
    if len(glucose)==0 or len(bp)==0:#make sure values not in training data get handled
        return p0,p1
    q0 = p0*glucose[0,1]*bp[0,1]#not normalized probs
    q1 = p1*glucose[0,2]*bp[0,2]
    total = q0+q1
    if total==0:#no division by 0
        return p0,p1
    return q0/total, q1/total#normalized probabilities returned

#2.2.2
#generate a lookup table for P(Y|X1,X2) using test data
def generate_lookup(test,p0,p1,glucose,bp):
    combinations = np.unique(test[:,:2],axis=0) #select all rows and first 2 columns, remove dupes, axis=0 means compare entire rows not just the individual vals
    table=[]
    for x1,x2 in combinations:#for each unique glucose and blood pressure paiar
        prob0, prob1 = inference(x1,x2,p0,p1,glucose,bp)
        table.append([x1,x2,prob0,prob1])
    return np.array(table)

#2.3.1
#generate prediction, for each test data poinpt(x1,x2), use the table for P(Y|X1,X2) to compute P(Y=1|x1,x2) and P(Y=0|x1,x2)
def generate_predictions(test,lookup_table):
    predictions=[]
    for row in test:
        x1 = row[0]
        x2 = row[1]
        match = lookup_table[(lookup_table[:,0]==x1)&(lookup_table[:,1]==x2)]#find matching glucose and bp in lookup,both must be true/match
        prob0 = match[0,2]
        prob1 = match[0,3]
        if prob1>prob0:#predict if P(Y=1) is greater than P(Y=0)
            predictions.append(1)
        else:
            predictions.append(0)
    return np.array(predictions)

#2.3.2compute the models accuracy
def compute_accu(test,predictions):
    correct = np.sum(predictions==test[:,2])
    accu = correct/len(test)
    return accu

train,test = stratified_split(data)
p0,p1 = prior_probs(train)
glucose_table = glucose_probs(train)
bp_table = bp_probs(train)
lookup_table = generate_lookup(test,p0,p1,glucose_table,bp_table)
predictions = generate_predictions(test, lookup_table)
accu = compute_accu(test,predictions)

#outputs

#2.1.1
print(f"2.1.1\nP(Y=0): {p0}\nP(Y=1):{p1}\n\n")
#2.1.2
print(f"2.1.2\nGlucose\tP(X1|Y=0)\tP(X1|Y=1)")
for row in glucose_table:
    print(f"{int(row[0])}\t{row[1]:.5f}\t\t{row[2]:.5f}")
#2.1.3
print(f"\n\n2.1.3\nBp\tP(X2|Y=0)\tP(X2|Y=1)")
for row in bp_table:
    print(f"{int(row[0])}\t{row[1]:.5f}\t\t{row[2]:.5f}")
#2.2.1 - just used values I chose to show this
prob0,prob1 = inference(45,85,p0,p1,glucose_table,bp_table)
print(f"\n\n2.2.1 - using values I chose\nP(Y|X1=45,X2=85): {prob0:.5f}, {prob1:.5f}")
prob0,prob1 = inference(40,77,p0,p1,glucose_table,bp_table)
print(f"P(Y|X1=40,X2=77): {prob0:.5f}, {prob1:.5f}")
#2.2.2
print(f"\n\n2.2.2\nGlucose\tBp\tP(Y=0|X1,X2)\tP(Y=1|X1,X2)")
for row in lookup_table:
    print(f"{int(row[0])}\t{int(row[1])}\t{row[2]:.5f}\t\t{row[3]:.5f}")
#2.3.1
print("\n\n2.3.1\nGlucose\tBp\tActual Y\tPredicted Y")
for i in range(len(test)):
    print(f"{test[i,0]}\t{test[i,1]}\t{test[i,2]}\t\t{predictions[i]}")
#2.3.2
print(f"\n\n2.3.2\nAccuracy: {accu*100:.2f}%")
