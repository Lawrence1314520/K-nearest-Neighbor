
import numpy as np

class KNN:
    # store the number of neighbors
    # later hold all training features and labels
    def __init__(self,k=3):
        self.k=k
        self.X_train=None
        self.y_train=None

    # it remembers everything
    def fit(self,X,y):
        
        self.X_train=X
        self.y_train=y
    
    def predict(self,X):
        
        # predict the whole testset, for example, with 30 flowers, we need 30 predictions
        # so we create a empty list to store them
        predictions=[]
        neighbors=[]
        # for i in range(len(X))
        for sample in X:
            pred,idx,labels,distances=self._predict_one(sample)
            # label=self._predict_one(sample)
            predictions.append(pred)
            neighbors.append((idx,labels,distances))

        return np.array(predictions),neighbors
    
    # the heart of KNN
    def _predict_one(self,sample):

        # we will store something like [0.23,0.56,1.63,...]
        # one distance for every training sample
        distances=[]
        # suppose example.shape is (120,4), then len(example) is 120

        for i in range(len(self.X_train)):
            # compare the new(sample) flower with all training flowers
            distance=self._euclidean_distance(
                sample,
                self.X_train[i]
            )
            distances.append(distance)

        # convert to np array
        distances=np.array(distances)
        # sort by element with ascending order, and return the index(original array) after sorting
        sorted_indices=distances.argsort()
        # find the index of kth nearest flowers
        k_indices=sorted_indices[:self.k]
        # find their label
        k_labels=self.y_train[k_indices]
        k_distances=distances[k_indices]

        # this statement counts how many times each calss appear among the k nearest neighbor
        # for example it output:
        # unique_labels=['hatchback','sedan','wagon']
        # counts       =[5          ,4      ,1]
        unique_labels,counts=np.unique(k_labels,return_counts=True)
        max_count=counts.max()
        # candidates,a numpy arry, find all classes that have the highest vote count
        candidates=unique_labels[counts==max_count]

        # when the length of candidates is 1,there is 1 class in it,which means no classes are tied
        if len(candidates)==1:
            prediction=candidates[0]
        else:
            best_label=None
            # start with a very large number
            best_dist_sum=float('inf')

            # this loop chooses the class that has the smallest totall distance to the test sample
            for label in candidates:
                mask=(k_labels==label)
                dist_sum=k_distances[mask].sum()
                if dist_sum<best_dist_sum:
                    best_dist_sum=dist_sum
                    best_label=label
            prediction=best_label
        return prediction,k_indices,k_labels,k_distances

    def _euclidean_distance(self,x1,x2):

        return np.sqrt(np.sum((x1-x2)**2))
       
