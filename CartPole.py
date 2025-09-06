import gymnasium as gym
import numpy as np

env = gym.make("CartPole-v1")

learningRate = 0.2
learningDecay = 0.9999
discountFactor = 0.99
episodeNum = 20000
epsilon = 1.0
epsilonDecay = 0.9999

epsilonMin = 0.0005
learningMin = 0.0005

bucketNums = (6, 8, 16, 14)

numStates = 1
for i in bucketNums:
    numStates *= i

qTable = np.zeros((numStates, 2))

cpBin = np.linspace(-2.5, 2.5, bucketNums[0] - 1)
cvBin = np.linspace(-2.1, 2.1, bucketNums[1] - 1)
paBin = np.linspace(-0.21, 0.21, bucketNums[2] - 1)
pavBin = np.linspace(-2.5, 2.5, bucketNums[3] - 1)

rewardHistory = []

def convertObs(observation):
    cpBucket = np.digitize(observation[0], cpBin)
    cvBucket = np.digitize(observation[1], cvBin)
    paBucket = np.digitize(observation[2], paBin)
    pavBucket = np.digitize(observation[3], pavBin)

    all_buckets = [cpBucket, cvBucket, paBucket, pavBucket]
    stateIndex = 0
    for i in range(len(all_buckets)):
        stateIndex = stateIndex * bucketNums[i] + all_buckets[i]

    return int(stateIndex)

for episode in range(episodeNum):
    observation, info = env.reset()
    currentState = convertObs(observation)
    episodeOver = False
    totalReward = 0
    stepsInEpisode = 0

    while not episodeOver:
        if np.random.uniform(0, 1) < epsilon:
            action = env.action_space.sample()
        else:
            action = np.argmax(qTable[currentState])
        
        newObservation, reward, terminated, truncated, info = env.step(action)
        newState = convertObs(newObservation)
        stepsInEpisode += 1
        totalReward += reward

        shapedReward = reward

        if terminated and stepsInEpisode < 500:
            shapedReward -= 50
        else:
            cpPenalty = abs(newObservation[0])
            shapedReward -= cpPenalty
            paBonus = 0.2095 - abs(newObservation[2])
            shapedReward += paBonus
        

        oldValue = qTable[currentState, action]
        nextMax = np.max(qTable[newState])
        newQValue = oldValue + learningRate * (shapedReward + discountFactor * nextMax - oldValue)
        qTable[currentState, action] = newQValue

        currentState = newState

        if terminated or truncated:
            episodeOver = True

    epsilon = max(epsilonMin, epsilon * epsilonDecay)
    learningRate = max(learningMin, learningRate * learningDecay)
    rewardHistory.append(totalReward)

    if (episode + 1) % 500 == 0:
        avgReward = np.mean(rewardHistory[-500:])
        print(f"Episode {episode + 1}/{episodeNum} | Average Reward (last 500): {avgReward:.2f}")

print("Training finished!!!")

env = gym.make("CartPole-v1", render_mode="human")
for i in range(3):
    observation, info = env.reset()
    currentState = convertObs(observation)
    episodeOver = False

    while not episodeOver:
        action = np.argmax(qTable[currentState])
        newObservation, reward, terminated, truncated, info = env.step(action)
        currentState = convertObs(newObservation)

        if terminated or truncated:
            episodeOver = True

np.save("qTable.npy", qTable)
env.close()
