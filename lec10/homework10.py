import numpy as np
import torch, torch.nn

def get_features(waveform, Fs):
    '''
    Get features from a waveform.
    @params:
    waveform (numpy array) - the waveform
    Fs (scalar) - sampling frequency.

    @return:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step,
        then keep only the low-frequency half (the non-aliased half).
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    
    '''
    #raise RuntimeError("You need to change this part")
    N = int(0.004*Fs)
    S = int(0.002*Fs)
    frames = np.array([waveform[m:m+N] for m in range(0,len(waveform)-N,S) ])
    mstft = np.abs(np.fft.fft(frames, axis=-1))
    sgram = 20*np.log10(np.maximum(mstft, 0.001*np.amax(mstft)))
    features = sgram[:,0:int(N/2)]
    
    framelength = int(0.025*Fs)
    frameskip = int(0.01*Fs)
    frames2 = np.array( [waveform[m:m+framelength] for m in range(0,len(waveform)-framelength,frameskip)])
    energy = np.sum(np.square(frames2), axis=-1)
    #print(energy)
    VAD = np.array([ 1 if energy[m]>0.1*np.amax(energy) else 0 for m in range(len(energy)) ])
    #print(VAD)
    startframes = [ m for m in range(1,len(VAD)) if VAD[m-1]==0 and VAD[m]==1 ]
    endframes = [ m for m in range(1,len(VAD)) if VAD[m-1]==1 and VAD[m]==0 ]
    #print(startframes)
    #print(endframes)

    labels = np.zeros(len(sgram))
    for (num,label) in [(1,'a'),(2,'i'),(3,'u'),(4,'e'),(5,'o')]:
        #print('Energy frame is',endframes[num-1],'out of',len(energy))
        #print('and sgram frame is',5*endframes[num-1]+4,'out of',len(sgram))
        labels[5*startframes[num-1]:5*endframes[num-1]+4] = num
    return features, labels

def train_neuralnet(features, labels, iterations):
    '''
    @param:
    features (NFRAMES,NFEATS) - numpy array of feature vectors:
        Pre-emphasize the signal, then compute the spectrogram with a 4ms frame length and 2ms step.
    labels (NFRAMES) - numpy array of labels (integers):
        Calculate VAD with a 25ms window and 10ms skip. Find start time and end time of each segment.
        Then give every non-silent segment a different label.  Repeat each label five times.
    iterations (scalar) - number of iterations of training

    @return:
    model - a neural net model created in pytorch, and trained using the provided data
    lossvalues (numpy array, length=iterations) - the loss value achieved on each iteration of training

    The model should be Sequential(LayerNorm, Linear), 
    input dimension = NFEATS = number of columns in "features",
    output dimension = 1 + max(labels)

    The lossvalues should be computed using a CrossEntropy loss.
    '''
    #raise RuntimeError("You need to change this part")
    NFRAMES, NFEATS = features.shape
    print(NFRAMES, NFEATS)
    NCLASSES = int(np.amax(labels))+1
    normlayer = torch.nn.LayerNorm(NFEATS,dtype=float)
    linearlayer = torch.nn.Linear(NFEATS,NCLASSES,dtype=float)
    model = torch.nn.Sequential(normlayer,linearlayer)
    lossfunction = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters())
    lossvalues = np.zeros(1000)
    for t in range(1000):
        z = model(torch.tensor(features,dtype=float))
        loss = lossfunction( z, torch.tensor(labels, dtype=int) ) 
        lossvalues[t] = loss.item()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model, lossvalues


def test_neuralnet(model, features):
    '''
    @param:
    model - a neural net model created in pytorch, and trained
    features (NFRAMES, NFEATS) - numpy array
    @return:
    probabilities (NFRAMES, NLABELS) - model output, transformed by softmax, detach().numpy().
    '''
    #raise RuntimeError("You need to change this part")
    testresults = model(torch.tensor(features,dtype=float))
    probabilities = testresults.softmax(-1,dtype=float).detach().numpy()
    return probabilities

