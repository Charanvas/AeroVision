import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math

class ArcFaceLoss(nn.Module):
    """ArcFace loss for face recognition"""
    def __init__(self, in_features, out_features, scale=64.0, margin=0.5):
        super(ArcFaceLoss, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scale = scale
        self.margin = margin
        
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin
        
    def forward(self, embeddings, labels):
        # Normalize features and weights
        embeddings = F.normalize(embeddings, dim=1)
        weight_norm = F.normalize(self.weight, dim=1)
        
        # Compute cosine similarity
        cosine = F.linear(embeddings, weight_norm)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2).clamp(0, 1))
        
        # Compute phi
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.threshold, phi, cosine - self.mm)
        
        # One-hot encode labels
        one_hot = torch.zeros(cosine.size(), device=embeddings.device)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        
        # Compute output
        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.scale
        
        return output

class SwinFaceRecognition(nn.Module):
    """Swin Transformer based Face Recognition Model"""
    def __init__(self, num_classes, model_name='swin_tiny_patch4_window7_224', 
                 embedding_size=512, pretrained=True, loss_type='arcface', 
                 margin=0.5, scale=64):
        super(SwinFaceRecognition, self).__init__()
        
        self.num_classes = num_classes
        self.embedding_size = embedding_size
        self.loss_type = loss_type
        
        # Load Swin Transformer backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0  # Remove classification head
        )
        
        # Get the number of features from backbone
        self.num_features = self.backbone.num_features
        
        # Embedding layer
        self.embedding = nn.Sequential(
            nn.Linear(self.num_features, embedding_size),
            nn.BatchNorm1d(embedding_size),
        )
        
        # Loss-specific layers
        if loss_type == 'arcface':
            self.classifier = ArcFaceLoss(embedding_size, num_classes, scale, margin)
            self.criterion = nn.CrossEntropyLoss()
        elif loss_type == 'cosface':
            self.classifier = nn.Linear(embedding_size, num_classes)
            self.criterion = nn.CrossEntropyLoss()
        else:  # softmax
            self.classifier = nn.Linear(embedding_size, num_classes)
            self.criterion = nn.CrossEntropyLoss()
    
    def forward(self, x, labels=None):
        """
        Forward pass
        
        Args:
            x: Input images
            labels: Ground truth labels (optional)
            
        Returns:
            If labels provided: (logits, embeddings, loss)
            If labels is None: embeddings only
        """
        # Extract features from backbone
        features = self.backbone(x)
        
        # Get embeddings
        embeddings = self.embedding(features)
        
        # Check if labels are provided
        if labels is not None:
            # Compute logits based on loss type
            if self.loss_type == 'arcface':
                logits = self.classifier(embeddings, labels)
            else:
                embeddings_norm = F.normalize(embeddings, dim=1)
                logits = self.classifier(embeddings_norm)
            
            # Compute loss
            loss = self.criterion(logits, labels)
            
            # ALWAYS return 3 values when labels provided
            return logits, embeddings, loss
        else:
            # Only return embeddings when no labels
            return embeddings
    
    def get_embedding(self, x):
        """Get normalized embeddings for inference"""
        with torch.no_grad():
            features = self.backbone(x)
            embeddings = self.embedding(features)
            embeddings = F.normalize(embeddings, dim=1)
        return embeddings

def create_model(config):
    """Create model based on configuration"""
    model = SwinFaceRecognition(
        num_classes=config.NUM_CLASSES,
        model_name=config.MODEL_NAME,
        embedding_size=config.EMBEDDING_SIZE,
        pretrained=config.PRETRAINED,
        loss_type=config.LOSS_TYPE,
        margin=config.MARGIN,
        scale=config.SCALE
    )
    
    return model