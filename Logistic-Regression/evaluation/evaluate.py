from sklearn.metrics import (accuracy_score,precision_score,recall_score,f1_score,confusion_matrix,classification_report)

class ModelEvaluation:
    def __init__(self,y_true,y_pred):
        self.y_true = y_true
        self.y_pred = y_pred
        self.accuracy = None
        self.precision = None
        self.recall = None
        self.f1 = None
        self.confusion = None
        self.report = None

    def eval(self):
        self.accuracy = accuracy_score(self.y_true,self.y_pred)
        self.precision = precision_score(self.y_true,self.y_pred,
                                         pos_label=0)
        self.recall = recall_score(self.y_true,self.y_pred,
                                   pos_label=0)
        self.f1 = f1_score(self.y_true,self.y_pred,pos_label=0)
        self.confusion = confusion_matrix(self.y_true,self.y_pred , labels=[0,1])
        self.report = classification_report(
            self.y_true,
            self.y_pred,
            target_names=["Malignant","Benign"],
            zero_division=0
        )

        return (
    self.accuracy,
    self.precision,
    self.recall,
    self.f1,
    self.confusion,
    self.report
)
