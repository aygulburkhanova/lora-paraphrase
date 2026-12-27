from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

def evaluate(y_true, y_pred):
    print('accuracy:', accuracy_score(y_true, y_pred))
    print('F1: ', f1_score(y_true, y_pred))
    print('Recall:', recall_score(y_true, y_pred))
    print('Precision:', precision_score(y_true, y_pred))

