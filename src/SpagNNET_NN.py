# SpagNNET Neural Network. #
import random

## VVV GLOBALS VVV ##
# Initializers, these will be set by whatever file imports and uses NeuralNetwork. #

DatasetPath          = ""
Dataset              = []
MaxQuota             = 0
InputNeurones        = 0
InputRelayNeurones   = 0
GeneralNeurones      = 0
MemoryNeurones       = 0
OutputNeurones       = 0
GlobalTemperature    = 0
Reward               = 0
Punishment           = 0
RewardTotalNet       = 0
SanityQuota          = 0
SanityStep           = 0
DatasetLength        = 0 # Because this is decided by the external program using the dataset, as I imagine it has to be based on tokens rather than the raw length.
LearningRate         = 0
BaselineSanity       = 0
ConfidenceThreshhold = 0
LR_ModifierReward    = 0.0
LR_ModifierPunish    = 0.0


## ^^^ GLOBALS ^^^ ##


## vvv Global 'Clamp' function vvv ##
def Clamp(pValue, pMinimum, pMaximum):
    return max(pMinimum, min(pValue, pMaximum))
## ^^^ 'Clamp' function ^^^ ##

### vvv Neural Network vvv ###
class NeuralNetwork():
    
    ### vvv General Neurone vvv ###
    '''This function contains the base code for a general neurone and will be copied from to create others.'''
    class GeneralNeurone():
        def __init__(self):
            self.Weights = [random.uniform(-1.0, 1.0) for Index in range(DatasetLength)]
            self.WeightsPrior = []
            self.RewardTotalNet = 0
            self.SanityQuota = BaselineSanity
            self.ThisNetReward = 0
            self.PrevScore = 0
        
        ### vvv Sanity Tracker vvv ###
        def SanityTracker(self, pReward, pPunishment, pSanityStep):
            # Uses parameters because punishment and reward are not stored, they change on each run of this, I only need the total stored and sanity quota stored.
            # Sanity step is also not tracked as it is just the amount sanity leaks each run.
            
            # Tracks net reward of all time. #
            self.RewardTotalNet += pReward - pPunishment
            
            # Tracks the net of this turn. #
            self.ThisNetReward = pReward - pPunishment
            
            # Scores previous nets to a 'leaky bucket' #
            self.SanityQuota += self.ThisNetReward - pSanityStep # Lower-limit of zero. #
            self.SanityQuota = Clamp(self.SanityQuota, 0, MaxQuota)
            
        ### ^^^ Sanity Tracker ^^^ ###
        
        
        ### vvv Memory Bias vvv ###
        '''

        This function acts as a 'store' of the prior weights for the OutputFunction.
        It also acts as a 'reward store', keeping track of what these weights recieved last run as punishment or reward
        
        '''
        def MemoryBias(self, pReward, pPunishment):
            # Tracks the last reward it got. (including when it did not change.)
            self.WeightsPrior = self.Weights.copy()
            self.PrevScore = pReward - pPunishment
            
        ### ^^^ Memory Bias ^^^ ###
            
        ### vvv Output Function vvv ###
        '''

        This function takes the input in and structures its chosen output based on the weights surrounding the input, it does not directly mutate the input.
        It also acts as a Mutation Function for the weights, it recieves the input and looks at the current weights in its memory bias along with the reward store.
        It does this by seeing if these weights last were punished or rewarded (net), if they were rewarded then it only changes them a tiny bit, influenced by the global Temperature.
        If they were punished then it mutates them significantly more, also influenced by the global temperature.
        
        If it gets neither then it will mutate at the normal LearningRate.
        If the outgoing connections are > 1 then it should use a 'WHOCODE' to figure out where the next output is sent to. (Implemented in 'Connections' Subclass, rather than here.
        
        '''
        def OutputFunction(self, pInput, pGlobalTemperature):
            if self.PrevScore > 0:
                MutationStrength = (LearningRate * LR_ModifierReward) * (pGlobalTemperature + 1)
            elif self.PrevScore == 0:
                MutationStrength = LearningRate
            elif self.PrevScore < 0:
                MutationStrength = (LearningRate * LR_ModifierPunish) * (pGlobalTemperature + 1)
                
            
            for WeightIndex in range(len(self.Weights)):
                self.Weights[WeightIndex] += random.uniform(-MutationStrength, MutationStrength)
                
            # Not really used during training as we will train with a global temperature of 0 so we score based on the knowledge, not on its randomness.
            def BestOfN(pDatasetLength):
                BestScore = None
                ChosenOutput = None
                for Windex in range(pDatasetLength):
                    Weight = self.Weights[Windex]
                    Score = -abs(Weight - pInput)
                    
                    Score += random.uniform(-pGlobalTemperature, pGlobalTemperature)
                    
                    if BestScore is None or Score > BestScore:
                        BestScore = Score
                        ChosenOutput = Dataset[Windex]
                
                return ChosenOutput
            
            
            ChosenOutput = BestOfN(DatasetLength)
            return ChosenOutput
            
        ### ^^^ Output Function ^^^ ###

    ### ^^^ General Neurone ^^^ ###
    
    
    
    ### vvv Memory Neurone vvv ###
    class MemoryNeurone():
        def __init__(self):
            self.RewardTotalNet = 0
            self.SanityQuota = BaselineSanity
            self.ThisNetReward = 0
            self.PrevScore = 0
        
        ### vvv Sanity Tracker vvv ###
        def SanityTracker(self, pReward, pPunishment, pSanityStep):
            # Uses parameters because punishment and reward are not stored, they change on each run of this, I only need the total stored and sanity quota stored.
            # Sanity step is also not tracked as it is just the amount sanity leaks each run.
            
            # Tracks net reward of all time. #
            self.RewardTotalNet += pReward - pPunishment
            
            # Tracks the net of this turn. #
            self.ThisNetReward = pReward - pPunishment
            
            # Scores previous nets to a 'leaky bucket' #
            self.SanityQuota += self.ThisNetReward - pSanityStep # Lower-limit of zero. #
            self.SanityQuota = Clamp(self.SanityQuota, 0, MaxQuota)
        
        ### ^^^ Sanity Tracker ^^^ ###
            
        
        '''
        
        This is the main 'brain' of a Memory Neurone, it handles saving data of the network.
        It should be able to independantly decide what data to store, and when to change what it is remembering,
        it should also be able to send data as an input to specific nodes when needed.
        These will be rewarded based on how often they are used by other neurones.
            (Will be defined in the file that uses this as this file is JUST the neural network and nothing else.)
        
        '''
        def RecollectionFunction(self, pInput):
            ## The only issue with this is that I don't know how to go about allowing it to send data to the ones it should do... ##
            ## Do neurones like, make a data request? and if they should... how should they go about doing that? Maybe when their best of N isn't good enough?... ##
            ## or like, when their sanity gets too low? ##
            ## How do I train them in a way that means they want to ask for data, or in a way that they are given the data? ##
            ## In theory, this should act like 'grounding', the memory neurone stores a peice of useful information that needs to be looked up regularly,
            ## like grammmar rules or smth... ##
            ## Ok, maybe like... general neurones have a 'confidence score', and if it drops to low on an output, before they return it they will try to recall some data from here, ##
            ## then use it as an input along with the one that was bad...? or just the weights... or maybe it does a seperate thing where it JUST- ###
            ## -Recalls, then changes the _weights_ based on the recollection, and then regenerates the output from the original input it was using before. ##
            ## Yeah, I think I'll use confidence threshhold system.... ##
            
        
            
    ### ^^^ Memory Neurone ^^^ ###

### ^^^ Neural Network ^^^ ###
