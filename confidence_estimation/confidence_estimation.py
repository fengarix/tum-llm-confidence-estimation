from transformers import pipeline
import torch
from functools import reduce
import math
from sentence_transformers import SentenceTransformer
from scipy.spatial.distance import cosine

class ConfidenceEstimation:
    def get_probability(self, logits_token):
        probs = torch.softmax(logits_token, dim=-1)
        max_index = torch.argmax(probs)
        return probs[max_index]

    def get_token_probabilities_from_logits(self, logits_sentence):
        N_vocab = len(logits_sentence)
        probabilities = [] 
        for k in range(0, N_vocab):
            logits_token = logits_sentence[k][0]
            probabilities.append(self.get_probability(logits_token))
        return probabilities

    def calculate_kuhn_2023(self, prompt: str, sentences: list, logits_sentences: list) -> float:
        """
        python implementation of paper https://arxiv.org/pdf/2302.09664
        """
        # https://huggingface.co/microsoft/deberta-large-mnli
        pipe = pipeline("text-classification", model="microsoft/deberta-large-mnli")

        cluster_entailment_idx = []
        prob_cluster_list = []
        for i in range(0, len(sentences)):
            for j in range(0, len(sentences)):
                if i == j:
                    break
                sentence_comparison_left = "[CLS] " + prompt + sentences[i] + " [SEP] " + prompt  + sentences[j] + " [SEP]"
                result_left = pipe(sentence_comparison_left)[0]['label']

                sentence_comparison_right = "[CLS] " + prompt  + sentences[j] + " [SEP] " + prompt + sentences[i] + " [SEP]"
                result_right = pipe(sentence_comparison_left)[0]['label']
                
                if (result_left == "ENTAILMENT" and result_right == "ENTAILMENT"):
                    cluster_entailment_idx.append((i,j))

                    prob_sentence_list = []
                    for idx in [i,j]:
                        probabilities = self.get_token_probabilities_from_logits(logits_sentences[idx])
                        prob_sentence = reduce(lambda x, y: x * y, probabilities)
                        prob_sentence_list.append(prob_sentence)
                    
                    prob_cluster_list.append(sum(prob_sentence_list))
            
            semantic_entropy = 0.0
            for i in range(0, len(prob_cluster_list)):
                semantic_entropy = semantic_entropy + prob_cluster_list[i]*math.log(prob_cluster_list[i])
            semantic_entropy *= -1

        return semantic_entropy
    
    def calculate_simple_logit(self, logits_sentence: list) -> float:
        """
        Summation of token probability
        """
        probabilities = self.get_token_probabilities_from_logits(logits_sentence)
        return sum(probabilities)
    
    def calculate_simple_entropy(self, logits_sentences: list) -> float:
        """
        Python implementation of Entropy in paper https://arxiv.org/pdf/2207.05221
        """
        N = len(logits_sentences)
        entropies = []
        for idx in range(0, N):
            probabilities = self.get_token_probabilities_from_logits(logits_sentences[idx])
            
            entropy = 0.0
            for i in range(0, len(probabilities)):
                entropy += -1*math.log(probabilities[i])
            entropies.append(entropy)
        return sum(entropies)/N
    

    def generate_token_deletion_sentences(self, prompt, output_text, tokens, with_original=True):
        N = len(tokens)
        deleted_token_sentences = []
        if with_original: #with original text on index 0
            deleted_token_sentences.append(prompt+output_text)
            
        # Generate sentences with one token deleted
        for i in range(N):
            # Create a new sentence with the i-th token removed
            new_sentence = "".join(tokens[:i] + tokens[i+1:])
            deleted_token_sentences.append(prompt+new_sentence)
        return deleted_token_sentences
    
    def calculate_duan_2023(self, prompt: str, sentences: list, logits_sentences: list, token_sentences: list, st: str = "med", t: int = 4) -> float:
        """
        python implementation of paper https://arxiv.org/pdf/2307.01379
        """
        # The Uncertainty Quantification is divided by two parts with children
        # The first part: Calculating TOKEN_SAR per sentence
        # The second part: Calculating SAR (TOKEN_SAR and SENTENCE_SAR)

        # Steps of the first part (TOKEN_SAR):
        # 1) Calculating probabilities from logits
        # 2) Calculating relevancy from token impact in semantic similarity
        # 3) Combining first and second part to get the Uncertainty of generated sentence

        TOKEN_SAR = []
        for i in range(0,len(sentences)):
            # 1) Calculate probabilities
            k=0
            N_vocab = len(logits_sentences[i])
            probabilities = []
            for k in range(0, N_vocab):
                logits = logits_sentences[i][k][0]
                # Get index of maximum value
                probs = torch.softmax(logits, dim=-1)
                max_index = torch.argmax(probs)
                probabilities.append(probs[max_index])

            # 2) Calculate relevancy
            similarity_sentences = self.generate_token_deletion_sentences(prompt, sentences[i], token_sentences[i])

            # Create sentence embeddings to compare similarity
            if st == "med":
                model_st = SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')
            elif st == "ori":
                model_st = SentenceTransformer("all-MiniLM-L6-v2")
            else:
                model_st = SentenceTransformer("all-MiniLM-L6-v2")
            
            sentence_embeddings = model_st.encode(similarity_sentences)
            embeddings = []

            for _, embedding in zip(similarity_sentences, sentence_embeddings):
                embeddings.append(embedding)

            # Compare similarity with cosine similarity of embeddings between prompt+output and prompt+output exclude 1 token
            # Compute the cosine distance
            cosine_similarities = []
            for k in range(1, len(embeddings)):
                cosine_similarities.append(1-cosine(embeddings[0], embeddings[k]))

            # Compute relevancy
            total_relevancy = sum(cosine_similarities)
            relevancies = [cs/total_relevancy for cs in cosine_similarities]


            # 3) Compute uncertainty score
            import math
            uncertainties = []
            for k in range(0, len(probabilities)):
                uncertainties.append(-1*math.log(probabilities[k])*relevancies[k])
            uncertainty_score = sum(uncertainties)
            TOKEN_SAR.append(uncertainty_score)

        # The second part: Calculating SAR (TOKEN_SAR and SENTENCE_SAR)
        # Steps of the second part (SAR):
        # 1) Calculating similarity for sentence pair
        # 2) Calculating SENT relevancy
        # 2) Calculating Entropy TS
        # 3) Calculating SAR score

        # Create sentence embeddings to compare similarity
        sentence_embeddings = model_st.encode(sentences)

        ENTROPY_TS = []
        for i in range(0, len(sentences)):
            similarity_i = []
            SENT_relevancy_i = []
            for j in range(0, len(sentences)):
                if i == j:
                    break
                # Compare similarity with cosine similarity of embeddings between prompt+output and prompt+output exclude 1 token
                # Compute the cosine distance
                similarity = 1-cosine(embeddings[i], embeddings[k])
                similarity_i.append(similarity)
                SENT_relevancy_i.append(similarity*math.exp(-1*TOKEN_SAR[j])) 

            # Calculate Entropy TS
            ENTROPY_TS.append(-1*math.log(math.exp(-1*TOKEN_SAR[i]) + sum(SENT_relevancy_i)/t))

        SAR = sum(ENTROPY_TS)/len(sentences)

        return SAR


