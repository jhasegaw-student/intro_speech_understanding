import numpy as np

def VAD(waveform, Fs):
    '''
    Extract the segments that have energy greater than 10% of maximum.
    Calculate the energy in frames that have 25ms frame length and 10ms frame step.
    
    @params:
    waveform (np.ndarray(N)) - the waveform
    Fs (scalar) - sampling rate
    
    @returns:
    segments (list of arrays) - list of the waveform segments where energy is 
       greater than 10% of maximum energy
    '''
    #raise RuntimeError("You need to change this part")
    frame_length = int(0.025*Fs)
    frame_skip = int(0.01*Fs)
    frames = [ waveform[m:m+frame_length] for m in range(0,len(waveform)-frame_length,frame_skip)]
    energy = np.array([ np.sum(np.square(frame)) for frame in frames ])
    VAD = [ 1 if energy[m]>0.1*max(energy) else 0 for m in range(len(energy))  ]
    start_times = [ m*frame_skip for m in range(1,len(VAD)) if VAD[m-1]==0 and VAD[m]==1 ]
    end_times = [ m*frame_skip for m in range(1,len(VAD)) if VAD[m-1]==1 and VAD[m]==0 ]
    segments = [ waveform[start_times[m]:end_times[m]] for m in range(len(start_times)) ]
    return segments

def segments_to_models(segments, Fs):
    '''
    Create a model spectrum from each segment:
    Pre-emphasize each segment, then calculate its spectrogram with 4ms frame length and 2ms step,
    then keep only the low-frequency half of each spectrum, then average the low-frequency spectra
    to make the model.
    
    @params:
    segments (list of arrays) - waveform segments that contain speech
    Fs (scalar) - sampling rate
    
    @returns:
    models (list of arrays) - average log spectra of pre-emphasized waveform segments
    '''
    #raise RuntimeError("You need to change this part")
    N = int(0.004*Fs)
    S = int(0.002*Fs)
    models = []
    for segment in segments:
        frames = np.array([ segment[m+1:m+N]-segment[m:m+N-1] for m in range(0,len(segment)-N,S) ])
        mstft = np.abs(np.fft.fft(frames, axis=1))
        sgram = 20*np.log10(np.maximum(mstft, 0.001*np.amax(mstft)))
        models.append(np.average(sgram[:,0:int(N/2)], axis=0))
    return models

def recognize_speech(testspeech, Fs, models, labels):
    '''
    Chop the testspeech into segments using VAD, convert it to models using segments_to_models,
    then compare each test segment to each model using cosine similarity,
    and output the label of the most similar model to each test segment.
    
    @params:
    testspeech (array) - test waveform
    Fs (scalar) - sampling rate
    models (list of Y arrays) - list of model spectra
    labels (list of Y strings) - one label for each model
    
    @returns:
    sims (Y-by-K array) - cosine similarity of each model to each test segment
    test_outputs (list of strings) - recognized label of each test segment
    '''
    #raise RuntimeError("You need to change this part")
    testsegments = VAD(testspeech, Fs)
    testspectra = segments_to_models(testsegments, Fs)
    K = len(testspectra)
    Y = len(models)
    sims = np.zeros((Y,K))
    for y in range(Y):
        ynorm = np.sqrt(np.sum(np.square(models[y])))
        for k in range(K):
            knorm = np.sqrt(np.sum(np.square(testspectra[k])))
            sims[y,k] = np.dot(models[y],testspectra[k])/(ynorm*knorm)
    test_outputs = []
    for k in range(K):
        test_outputs.append(labels[np.argmax(sims[:,k])])
    return sims, test_outputs
    


