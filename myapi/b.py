import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, precision_score, f1_score, recall_score    
#Load dataset
data=load_breast_cancer()
x=data.data
y=data.target
#train test split
x_train, x_test,y_train,y_test=train_test_split(x,y,test_size=0.3, random_state=45)
#model 1- without hyperaramaters --> default 
model=DecisionTreeClassifier()
model.fit(x_train,y_train)
y_pred_default=model.predict(x_test)
print("accuracy of deafult model : ", accuracy_score(y_test,y_pred_default))
print("confusion matrix ", confusion_matrix(y_test,y_pred_default))
print("f1 score ", f1_score(y_test,y_pred_default)) 
print("recall ", recall_score(y_test,y_pred_default))
print("precision", precision_score(y_test,y_pred_default))
#print("classification report ", classification_report(y_test,y_pred_default))

#model 2 - with hyperparmeters
model2=DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_split=5, min_samples_leaf=3)
model2.fit(x_train,y_train)
y_pred2=model2.predict(x_test)
print("accuracy of tuned model: ", accuracy_score(y_test,y_pred2))
print("confusion matrix ", confusion_matrix(y_test,y_pred2))
print("f1 score ", f1_score(y_test,y_pred2))
print("recall ", recall_score(y_test,y_pred2))
print("precision", precision_score(y_test,y_pred2))
#model 3--> pruning
model3=DecisionTreeClassifier(ccp_alpha=0.01)
model3.fit(x_train,y_train)
y_pred3=model3.predict(x_test)
print("accuracy of pruned model: ", accuracy_score(y_test,y_pred3))
print("confusion matrix ", confusion_matrix(y_test,y_pred3))
print("f1 score ", f1_score(y_test,y_pred3))
print("recall ", recall_score(y_test,y_pred3))
print("precision", precision_score(y_test,y_pred3))