# Chapter 1 — The Machine Learning Landscape

> **Beginner-friendly theory notes**  
> Based on Chapter 1 of *Hands-On Machine Learning with Scikit-Learn and PyTorch* by Aurélien Géron.
>
> These notes explain the chapter's concepts in original, simple language. They focus on theory, definitions, comparisons, examples, and diagrams. Practical Python implementation is intentionally left for later chapters and case studies.

---

## What you will learn in this chapter

By the end of this chapter, you should be able to:

- Explain what machine learning means and when it is useful.
- Recognize common real-world machine learning applications.
- Distinguish supervised, unsupervised, semi-supervised, self-supervised, and reinforcement learning.
- Explain batch learning and online learning.
- Compare instance-based learning with model-based learning.
- Understand the usual flow of a machine learning project.
- Identify common problems such as insufficient data, sampling bias, noisy data, overfitting, and underfitting.
- Explain training, validation, test, and train-dev sets.
- Understand why hyperparameters must be selected carefully and why the test set should be kept separate.
- Explain data mismatch and the No Free Lunch theorem.

---

# 1. What Is Machine Learning?

## 1.1 Simple definition

**Machine Learning (ML)** is a way of making computers learn patterns from data so that they can perform a task without requiring a programmer to write every rule by hand.

In traditional programming, a person writes rules and the computer follows them. In machine learning, we provide examples and a learning algorithm finds useful patterns in those examples.

**Example — Email spam detection:** Instead of manually writing a long list of rules for every possible spam message, we show a learning algorithm many emails that have been identified as spam or normal. The algorithm learns patterns that help it classify new emails.

## 1.2 Two well-known definitions

- **Arthur Samuel (1959):** Machine learning gives computers the ability to learn without being explicitly programmed.
- **Tom Mitchell (1997):** A program learns when its performance at a task improves through experience, according to a chosen measure of performance.

Mitchell's definition can be remembered through three parts:

| Symbol | Meaning | Spam-filter example |
|---|---|---|
| **T — Task** | What the program must do | Identify spam emails |
| **E — Experience** | The examples or data from which it learns | Emails marked as spam or normal |
| **P — Performance** | How we measure success | Percentage of emails classified correctly (accuracy) |

A program is learning when experience helps it perform its task better according to the selected performance measure.

## 1.3 Important machine learning terms

| Term | Easy meaning |
|---|---|
| **Dataset** | A collection of data used in a project. |
| **Training set** | The part of the dataset used to teach the model. |
| **Training instance / sample** | One individual example in the training set. For example, one email. |
| **Feature** | An input property used by the model. For an email, this could be its words, sender, or links. |
| **Predictor / attribute** | Other names often used for a feature. |
| **Label** | The correct category for an example, such as `spam` or `not spam`. |
| **Target** | The value the model must predict. This word is especially common in regression. |
| **Model** | The learned system that uses patterns from data to make predictions. Neural networks and random forests are examples of models. |
| **Learning algorithm** | The procedure that learns a model from the training data. |
| **Performance measure** | A measure used to judge how well the model performs. |
| **Accuracy** | The proportion of predictions that are correct; commonly used for classification. |

> **Important:** Simply storing or downloading a large amount of data does not mean that a computer has learned. Learning happens when a system uses data to improve its performance on a task.

---

# 2. Why Use Machine Learning?

Machine learning is useful when manually writing and maintaining rules becomes difficult, when a problem is too complex for a fixed set of rules, or when patterns change over time.

## 2.1 Traditional programming vs. machine learning

Consider the problem of identifying spam emails.

### Traditional programming approach

1. A person studies examples of spam and notices suspicious words or patterns.
2. The person writes rules to detect those patterns.
3. The rules are tested and modified until the program is acceptable.

As the number of patterns grows, the program can become complicated and difficult to maintain.

### Machine learning approach

1. Collect examples of spam and normal emails.
2. Give these examples to a learning algorithm.
3. The algorithm discovers patterns that help distinguish the two groups.
4. Use the trained model to classify new emails.

The model can learn new spam patterns when it is trained with updated examples.

```mermaid
flowchart TD
    A[Traditional programming] --> B[Human writes rules]
    C[Input data] --> D[Program follows rules]
    B --> D
    D --> E[Output]

    F[Machine learning] --> G[Examples and correct answers]
    G --> H[Learning algorithm]
    H --> I[Trained model]
    J[New input] --> I
    I --> K[Prediction]
```

## 2.2 How ML adapts to changing patterns

Suppose spammers learn that emails containing the phrase **“4U”** are blocked. They may start using **“For U”** instead.

- A traditional rule-based filter may need a programmer to add another rule.
- A machine learning filter can learn from newly reported spam examples and recognize the new pattern after retraining or updating.

This ability is valuable in environments where patterns keep changing.

## 2.3 Problems that are too complex for hand-written rules

Some tasks involve too many variations for a practical list of manually written rules.

For example, speech recognition must handle different speakers, accents, speaking speeds, background noise, and languages. A few fixed rules cannot cover all these variations. A model trained on many audio examples can learn patterns that are difficult to describe manually.

## 2.4 Machine learning can help people discover patterns

A trained model can sometimes reveal relationships that people did not expect. Studying these discovered patterns can improve our understanding of a problem.

Finding useful patterns in large collections of data is called **data mining**. Machine learning techniques are often useful for data mining.

## 2.5 When is machine learning a good choice?

Machine learning is particularly useful for:

1. **Rule-heavy problems:** Existing solutions require many rules and frequent maintenance.
2. **Complex problems:** A traditional, hand-written solution is difficult or ineffective.
3. **Changing environments:** The system needs to adapt by learning from newer data.
4. **Discovering insights:** We want to find hidden patterns in a large amount of data.

The chapter also places today's applications in a longer history: optical character recognition (OCR) is an older specialized ML application; spam filtering became a mainstream use; and ML now supports features such as voice prompts, automatic translation, image search, product recommendations, and conversational assistants.

---

# 3. Examples of Machine Learning Applications

The chapter introduces several applications and connects each one to a type of task or technique.

| Real-world problem | ML task | Main idea / techniques mentioned in the chapter |
|---|---|---|
| Checking products on a production line | Image classification | Classify product images, commonly using CNNs or vision transformers. |
| Finding the exact location and shape of a tumor in a brain scan | Semantic image segmentation | Classify pixels so the affected region can be identified. |
| Classifying news articles | Text classification | Use natural language processing (NLP) to assign categories to text; the chapter discusses RNNs, CNNs, and transformers, noting the strength of transformers for this task. |
| Detecting offensive comments | Text classification | Identify harmful or inappropriate text. |
| Summarizing long documents | Text summarization | Produce a shorter version of a document while keeping its important information. |
| Estimating genetic disease risk from long DNA sequences | Sequence-pattern analysis | The chapter notes that state-space models can be useful for very long sequences. |
| Creating a chatbot or personal assistant | Natural language processing | Combine language understanding and question-answering capabilities. |
| Forecasting a company's future revenue | Regression | Predict a numerical value using models such as linear regression, polynomial regression, support vector regression, random forests, or neural networks. |
| Responding to voice commands | Speech recognition | Process audio sequences using neural-network approaches such as RNNs, CNNs, or transformers. |
| Detecting credit-card fraud | Anomaly detection | Find transactions that differ from normal behavior; the chapter mentions isolation forests, Gaussian mixture models, and autoencoders as possible approaches. |
| Grouping customers by purchasing behavior | Clustering | Discover groups of similar customers without predefined group labels; examples of algorithms include k-means and DBSCAN. |
| Displaying complex data in a simpler diagram | Data visualization / dimensionality reduction | Reduce many dimensions to a form that is easier to inspect. |
| Recommending products | Recommender systems | Predict what a customer may want based on previous behavior and patterns across customers. |
| Training a game-playing bot | Reinforcement learning | Learn actions that maximize rewards over time. |

**Remember:** A real application can combine multiple tasks and models. The table identifies the main task highlighted by the chapter, not necessarily every component of a production system.

---

# 4. Types of Machine Learning Systems

Machine learning systems can be classified using three separate questions:

1. **What guidance does the system receive during training?**  
   Supervised, unsupervised, semi-supervised, self-supervised, or reinforcement learning.
2. **How does the system receive training data over time?**  
   Batch learning or online learning.
3. **How does the system generalize to new examples?**  
   Instance-based learning or model-based learning.

These categories are **not mutually exclusive**. A system can belong to one category from each group. For example, the chapter describes a spam filter that learns from human-labeled spam and normal emails, updates as new data arrives, and uses a predictive model. It is therefore supervised, online, and model-based at the same time.

## 4.1 Learning based on the amount and type of supervision

### A. Supervised Learning

**Definition:** In supervised learning, the training examples include the correct answers. These correct answers are called **labels** or **targets**.

The algorithm learns a relationship between the input features and the known answers. After training, it uses that relationship to predict answers for new examples.

**Example — Spam classification:**

| Email features (input) | Correct label (answer) |
|---|---|
| Suspicious links and promotional wording | Spam |
| A normal message from a known contact | Not spam |
| A message advertising a fake prize | Spam |

The label is available during training. The trained model later predicts the label of an email it has not seen before.

There are two common supervised learning tasks:

#### 1. Classification

Classification predicts a **category or class**.

Examples:
- Spam or not spam.
- Cat, dog, or bird.
- Fraudulent or legitimate transaction.

The output is a class label. A classification model may also estimate the probability that an example belongs to a class.

#### 2. Regression

Regression predicts a **numerical value**.

Examples:
- House price.
- Car price.
- Next year's revenue.
- A temperature value.

The output is a number rather than a category.

| Classification | Regression |
|---|---|
| Predicts a class/category | Predicts a numerical value |
| Example: spam / not spam | Example: house price = ₹50 lakh |
| Output is usually a label | Output is a number |

> **Terminology:** In supervised learning, *target* and *label* are often used similarly. *Target* is more common in regression, while *label* is more common in classification. Input columns may be called features, predictors, or attributes.

**Extra point from the chapter:** The names of algorithms do not always tell you their task. For example, logistic regression is commonly used for classification because it can estimate the probability of belonging to a class.

### B. Unsupervised Learning

**Definition:** In unsupervised learning, the training data does not contain the correct answers or labels. The algorithm tries to discover structure or patterns on its own.

Imagine that a website has information about thousands of visitors but does not know what groups those visitors belong to. An unsupervised algorithm may discover groups of visitors with similar interests or behavior.

Important unsupervised learning tasks include:

#### 1. Clustering

Clustering groups similar data points together.

**Example:** A website groups visitors according to age group, interests, location, and visiting behavior. The groups are discovered from the data; they are not supplied in advance.

```mermaid
flowchart TD
    A[Unlabeled data] --> B[Clustering algorithm]
    B --> C[Group 1: similar examples]
    B --> D[Group 2: similar examples]
    B --> E[Group 3: similar examples]
```

#### 2. Visualization

Visualization algorithms transform complex data into a two- or three-dimensional representation so that people can inspect its structure. A useful visualization tries to preserve important relationships, such as which groups are close together or far apart.

#### 3. Dimensionality Reduction

Dimensionality reduction simplifies data by reducing the number of features while trying to retain as much useful information as possible.

For example, a car's age and mileage may be strongly related. A dimensionality reduction method may combine related information into a smaller representation of the car's wear and tear. Creating a useful new representation from existing features is called **feature extraction**.

Why reduce dimensions?
- The data may require less storage and memory.
- Some algorithms may run faster.
- In some cases, removing unnecessary complexity can improve model performance.

#### 4. Anomaly Detection

Anomaly detection attempts to identify examples that are unusual compared with normal examples.

Examples:
- An unusual credit-card transaction.
- A defective product in a manufacturing line.
- An abnormal measurement from a machine.

The system learns what normal examples generally look like and identifies cases that are sufficiently different.

#### 5. Novelty Detection

Novelty detection looks for new examples that differ from the examples in a **clean training set**.

The important difference is the training data:
- **Anomaly detection** may treat very rare examples as suspicious, even when they are technically valid members of a group.
- **Novelty detection** expects the training set to contain only the normal examples we want to recognize. It then looks for previously unseen types of examples.

**Example from the chapter:** If a dataset contains many dog pictures and a small number of Chihuahua pictures, an anomaly detector may consider Chihuahuas unusual because they are rare. A novelty detector trained on a clean dataset that already includes Chihuahuas should not treat a new Chihuahua picture as a novelty merely because it is a Chihuahua.

#### 6. Association Rule Learning

Association rule learning searches for relationships between items or attributes in large datasets.

**Example:** A supermarket may discover that customers who purchase barbecue sauce and potato chips often also purchase steak. The store can use this information when arranging products or planning promotions.

### C. Semi-Supervised Learning

**Definition:** Semi-supervised learning uses a dataset that contains **some labeled examples and many unlabeled examples**.

Why is it useful? Getting labels can require human effort, time, and money. It may be easier to collect many examples than to label every example.

**Example — Organizing family photographs:**
1. A photo service groups pictures that appear to contain the same person. This grouping step can be unsupervised.
2. A user identifies one group as belonging to a particular person.
3. The system can use that label to help identify the person in the other pictures in the group.

Many semi-supervised approaches combine unsupervised and supervised methods. For instance, similar examples may first be grouped, and labels may then be assigned to unlabeled examples based on the labeled examples in their groups.

### D. Self-Supervised Learning

**Definition:** Self-supervised learning creates training targets automatically from data that originally has no labels. The model creates a learning task from the data itself.

**Example — Reconstructing a hidden part of an image:**
1. Start with an image that has no human-provided label.
2. Hide a small part of the image.
3. Give the partially hidden image to the model as input.
4. Use the original image as the target.
5. Train the model to reconstruct the missing part.

```mermaid
flowchart LR
    A[Unlabeled image] --> B[Hide a small region]
    B --> C[Masked image: model input]
    A --> D[Original image: training target]
    C --> E[Model learns to reconstruct]
    D --> E
```

The model may become useful for image restoration, but often the purpose is to learn a helpful representation that can later be adapted to another task.

#### Self-supervised learning and transfer learning

Suppose we want a model that identifies pet species. We may first train it to reconstruct masked parts of many unlabeled pet images. During this process, it can learn useful visual patterns. We can then adapt it and fine-tune it using labeled cat, dog, and other pet images.

**Transfer learning** means reusing knowledge learned for one task to help with another task. It is especially important in deep learning because training a large model from the beginning can require a lot of data and computing resources.

Large language models are also trained using self-supervised ideas. For example, a model may learn to predict missing or masked words from large collections of text and later be adapted for applications such as sentiment analysis or chatbots.

**How is self-supervised learning different from unsupervised learning?**

- Both can begin with data that has no human-provided labels.
- Unsupervised learning commonly looks for structure, such as clusters or unusual examples.
- Self-supervised learning automatically creates targets and trains the model to predict them. In that sense, its training process resembles supervised learning.

### E. Reinforcement Learning

**Definition:** Reinforcement learning (RL) trains an agent to choose actions by interacting with an environment and receiving rewards or penalties.

Important terms:

| Term | Meaning |
|---|---|
| **Agent** | The learner or decision-maker. |
| **Environment** | The world or situation in which the agent acts. |
| **Action** | A choice made by the agent. |
| **Reward** | Feedback indicating how useful an action or outcome was. |
| **Policy** | The strategy that tells the agent which action to choose in a given situation. |

The agent's goal is to learn a policy that maximizes the total reward over time, not merely to get a reward for one isolated action.

```mermaid
flowchart LR
    A[Agent] -->|Chooses action| B[Environment]
    B -->|New situation and reward| A
```

**Examples:**
- A robot learns how to walk across different surfaces.
- A game-playing agent learns which moves lead to better outcomes.
- AlphaGo learned a strategy for the game of Go by studying games and playing against itself. When it later played against a human champion, it used the learned policy rather than continuing to learn during that match.

### Summary: The five supervision categories

| Learning type | Are human-provided labels available? | Main goal | Example |
|---|---|---|---|
| **Supervised** | Yes, labels are provided | Predict a known target or class | Spam classification, house-price prediction |
| **Unsupervised** | No | Discover structure in data | Customer clustering, anomaly detection |
| **Semi-supervised** | Some examples are labeled | Learn from a mixture of labeled and unlabeled data | Grouping and naming people in photos |
| **Self-supervised** | No human labels are needed; targets are generated from the data | Learn by predicting part of the data from another part | Predicting masked image regions or words |
| **Reinforcement** | No fixed answer label for every action; feedback comes as rewards or penalties | Learn a policy through interaction | Robot walking, game-playing agent |

---

## 4.2 Batch Learning vs. Online Learning

This classification asks: **How does the model receive new training data?**

### A. Batch Learning

**Definition:** In batch learning, the model is trained using the available training data as a whole. It generally does not keep learning from new examples while it is running in production.

Typical process:
1. Collect a dataset.
2. Train the model using the dataset.
3. Evaluate and deploy the trained model.
4. The deployed model makes predictions but does not automatically learn from each new input.
5. When enough new data becomes available, train a new version and replace the old one.

This training process is generally performed **offline**, before deployment. The chapter also calls this offline learning.

#### Data drift / model rot

The world can change while a deployed model stays the same. As a result, its predictions may gradually become less useful. This decline is often called **data drift** or **model rot** in the chapter's discussion.

Examples:
- Spam messages change their wording.
- Customer preferences change.
- Financial patterns change.
- Even image data can change because cameras, formats, lighting, or image quality change.

A common response is to retrain the model regularly using newer data. How often this is needed depends on how quickly the underlying data changes.

#### Limitations of batch learning

- Retraining may take a long time.
- Training on the full dataset may require substantial CPU, memory, storage, and network resources.
- A model may become outdated between retraining cycles.
- Very large datasets may make repeated full training impractical.
- Devices with limited resources may not be able to store or process all the training data.

### B. Online Learning

**Definition:** In online learning, the model learns incrementally as data arrives. It may receive examples one at a time or in small groups called **mini-batches**.

The model can update itself using new data without restarting training from the beginning on the entire dataset.

```mermaid
flowchart TD
    A[New data arrives] --> B[Online learning algorithm]
    B --> C[Model is updated]
    C --> D[Model makes predictions]
    D --> A
```

#### When is online learning useful?

- When data changes rapidly and the model needs to adapt quickly.
- When computing resources are limited.
- When data is too large to fit into one machine's memory.
- When a model is trained on a device that receives data continuously.

#### Out-of-core learning

**Out-of-core learning** means training on a dataset that is too large to fit into a computer's main memory.

The algorithm processes one part of the data, performs a learning step, loads another part, and repeats until it has processed the dataset. Online learning methods can make this possible.

#### Learning rate

The **learning rate** controls how quickly an online learning system adapts to new data.

| High learning rate | Low learning rate |
|---|---|
| Adapts quickly to new patterns. | Adapts more slowly. |
| May forget older patterns quickly. | Retains more influence from older learning. |
| More sensitive to noisy or unusual new data. | Less sensitive to short sequences of noisy or unrepresentative examples. |

A model that adapts too aggressively can suffer from **catastrophic forgetting** (also called catastrophic interference): it learns new information but loses important older knowledge.

#### Risks of online learning

Because the model keeps learning, feeding it bad data can damage its performance. Bad data might come from a faulty sensor, a software bug, or someone deliberately trying to manipulate the system.

Therefore, online systems need close monitoring. If performance drops or inputs become abnormal, learning may need to be stopped and the system may need to return to a previously reliable model.

### Batch vs. online: comparison

| Point | Batch learning | Online learning |
|---|---|---|
| Training style | Trains using the available dataset as a whole | Learns incrementally from incoming data |
| Updating | Usually requires a new training run | Can update as new data arrives |
| Adaptation | Depends on how often retraining happens | Can adapt quickly |
| Resource demand | Full training can be resource-intensive | Each update can be relatively small |
| Large datasets | Full training may be difficult | Can support out-of-core learning |
| Main risk | Model becomes outdated between retraining runs | Bad incoming data can quickly reduce performance |

> **Naming tip:** In this chapter, *batch learning* means learning from the full dataset, while *online learning* means incremental learning. Out-of-core learning can still be performed offline; the word *online* here mainly refers to incremental updates, not necessarily a live internet connection.

---

## 4.3 Instance-Based Learning vs. Model-Based Learning

This classification asks: **How does the system generalize from examples it has already seen to new examples?**

The goal of most ML systems is not merely to perform well on the training examples. It is to make useful predictions for new examples that were not used during training. This ability is called **generalization**.

### A. Instance-Based Learning

**Definition:** Instance-based learning stores or remembers training examples and uses a similarity measure to compare a new example with those known examples.

In simple words, it learns examples by heart and uses similar past examples to make a decision.

**Example — Spam detection:** A simple system could flag a new email if it is very similar to emails already marked as spam. Similarity might be estimated by comparing the words the emails share.

**Example — k-Nearest Neighbors (k-NN):** To classify a new data point, the algorithm finds the `k` most similar training points (the nearest neighbors) and uses their labels to make a prediction. For regression, it can combine the neighbors' numerical target values.

The chapter compares this approach with the GDP/life-satisfaction example. Puerto Rico's GDP per capita is closest to Poland's in the small example dataset, so a one-neighbor method would use Poland's life-satisfaction value (6.1). Using the three nearest countries—Poland, Portugal, and Estonia—and averaging their scores gives about 5.73. This is a k-nearest-neighbors regression example, and it differs from the linear model's prediction of about 6.02.

**Advantages:**
- Conceptually simple.
- Can be useful when examples change and similar past cases are informative.
- Can work well on some small datasets.

**Limitations:**
- The training examples, or a useful representation of them, may need to be available when making predictions.
- Searching for similar examples can be slow when the dataset is large.
- It can struggle with high-dimensional data, such as complex images.

### B. Model-Based Learning

**Definition:** Model-based learning studies the training examples and builds a model that captures patterns in the data. The trained model is then used to make predictions.

Instead of comparing every new example directly with stored examples, the system uses the learned model to generalize.

#### Example — Does more money relate to greater life satisfaction?

The chapter uses a simplified example involving a country's GDP per capita and its life-satisfaction score.

A plot of the two variables suggests a roughly increasing linear relationship. A simple linear model can represent that relationship:

\[
\text{life satisfaction} = \theta_0 + \theta_1 \times \text{GDP per capita}
\]

Here:
- \(\theta_0\) is the intercept (where the line starts on the vertical axis).
- \(\theta_1\) is the slope (how much the prediction changes when GDP per capita changes by one unit).
- These values are called **model parameters**.

The model's job is to find parameter values that fit the training data according to a chosen performance or error measure.

The chapter's example obtains approximately:

- \(\theta_0 = 3.75\)
- \(\theta_1 = 6.78 \times 10^{-5}\)

Using the model with Puerto Rico's GDP-per-capita figure gives a predicted life-satisfaction value of approximately **6.02**. This is a prediction, not a guarantee that the true value must be exactly 6.02.

#### Model selection, training, and inference

| Stage | Meaning |
|---|---|
| **Model selection** | Choose the type of model and specify its structure. For example, choose a linear model with one input feature. |
| **Training** | Use a learning algorithm to find parameter values that make the model fit the training data according to a selected objective. |
| **Inference** | Use the trained model to make predictions for new examples. |

#### Cost function and performance measure

To train a model, we need a way to judge its predictions.

- A **utility function** or **fitness function** measures how good a model is. The goal is to maximize it.
- A **cost function** or **loss function** measures how bad a model is. The goal is to minimize it.

For linear regression, a cost function commonly measures the difference between predicted values and the actual training targets.

#### Model parameters vs. hyperparameters

| Model parameter | Hyperparameter |
|---|---|
| A value learned by the training algorithm. | A setting chosen before training. |
| The algorithm adjusts it while fitting the model. | It controls how the learning process or model is configured. |
| Example: slope and intercept of a trained linear model. | Example: the strength of a regularization constraint. |

**Important distinction:** Model selection chooses the model type and structure. Training finds the model parameters. Hyperparameter tuning chooses suitable settings for the learning algorithm or model configuration.

### Instance-based vs. model-based: comparison

| Point | Instance-based | Model-based |
|---|---|---|
| Main idea | Compare a new example with stored examples | Learn a model that represents patterns in the examples |
| How prediction happens | Use similarity to known instances | Apply the trained model to the new input |
| Example | k-Nearest Neighbors | Linear regression |
| Key resource | Stored examples and similarity search | The trained model and its parameters |

### Other learning approaches mentioned in the chapter

The chapter briefly points out that there are additional categories:

- **Ensemble learning:** Train multiple models and combine their predictions to obtain a stronger result.
- **Federated learning:** Train models across multiple devices without sharing their raw data directly, helping protect privacy.
- **Meta-learning:** A learning-to-learn approach in which a model learns how to adapt to new tasks quickly, often with limited data.

---

# 5. A Typical Machine Learning Workflow

A common model-based machine learning project follows this general path:

```mermaid
flowchart TD
    A[Collect and study data] --> B[Choose a model type]
    B --> C[Choose a performance measure or cost function]
    C --> D[Train the model on training examples]
    D --> E[Learning algorithm finds model parameters]
    E --> F[Use the trained model on new examples]
    F --> G[Check whether it generalizes well]
```

In plain language:

1. **Study the data:** Understand the examples and the problem.
2. **Select a model:** Decide what kind of model may represent the relationship.
3. **Choose an objective:** Decide how to measure good or bad predictions.
4. **Train:** Allow the learning algorithm to find suitable model parameters.
5. **Predict:** Use the trained model on new inputs. This is called inference.
6. **Check generalization:** Verify whether the model works on examples it did not see during training.

The chapter's GDP and life-satisfaction example illustrates this flow. It studies the data, chooses a linear model, trains it to fit the examples, and then uses it to estimate a value for a country not included in the training examples.

---

# 6. Main Challenges of Machine Learning

Two broad things can go wrong in an ML project:

1. **Bad data:** The examples are insufficient, biased, inaccurate, noisy, or contain unhelpful features.
2. **Bad model:** The model is too simple, too complex, or unsuitable for the data.

Even after solving these problems, a model may face operational issues when deployed.

## 6.1 Insufficient Quantity of Training Data

Many ML algorithms need a large number of examples to learn reliable patterns.

- Simple tasks may require thousands of examples.
- Difficult tasks such as image or speech recognition may require millions of examples.
- Reusing a suitable pretrained model through **transfer learning** can reduce how much task-specific labeled data is needed.

### Why does data quantity matter?

A model can only learn from the examples it receives. When there are too few examples, the data may fail to represent the many situations the model will meet later.

The chapter discusses research suggesting that, for some complex problems, giving algorithms more data can improve results substantially—even when the algorithms themselves are relatively simple. This does not mean that algorithms no longer matter. Small and medium-sized datasets are common, and obtaining more data can be expensive or difficult.

## 6.2 Nonrepresentative Training Data

**Definition:** Training data is nonrepresentative when it does not properly reflect the real examples on which the model is expected to work.

A model trained on a nonrepresentative sample may learn a misleading pattern and perform poorly on the real population.

**Example:** Suppose a model predicts life satisfaction from GDP per capita, but the training data contains only countries in a middle income range. It may learn a relationship that fails for very poor or very rich countries because those groups were missing from training.

### Sampling noise and sampling bias

- **Sampling noise:** A small sample may differ from the real population simply by chance.
- **Sampling bias:** The method used to collect the sample systematically favors some kinds of examples and leaves out others.

A very large dataset can still be biased if it was collected in a flawed way.

### Example of sampling bias

The chapter describes a 1936 US election poll by *The Literary Digest*. It sent a very large number of polls and received millions of responses, but its prediction was wrong. Its sampling method favored wealthier people because it relied on sources such as telephone directories and magazine-subscription lists. In addition, fewer than one-quarter of the people contacted responded. This created **nonresponse bias**, a form of sampling bias in which people who do not respond may differ from people who do.

**Main lesson:** A large sample is not automatically a representative sample. The way data is collected matters.

## 6.3 Poor-Quality Data

Training data may contain:
- Incorrect values.
- Outliers.
- Measurement noise.
- Missing features or missing values.

These problems can make it difficult for the algorithm to find the real patterns in the data.

Possible decisions include:
- Correcting clear errors.
- Removing or investigating extreme outliers when appropriate.
- Removing an instance if it is unusable.
- Removing a feature if it is unreliable or not useful.
- Filling missing values, for example with a suitable typical value such as the median.
- Comparing approaches that use a feature with approaches that do not.

There is no single cleaning decision that is correct for every dataset. The choice depends on the problem and the meaning of the data.

## 6.4 Irrelevant Features

A model needs useful information. If important features are missing or too many irrelevant features are included, learning can become difficult.

The process of preparing useful input features is called **feature engineering**. The chapter identifies three activities:

1. **Feature selection:** Choose the most useful features from those already available.
2. **Feature extraction:** Combine or transform existing features to create a more useful representation.
3. **Creating new features:** Collect additional data to introduce useful information that was not present before.

**Remember:** More features do not automatically mean a better model. Feature usefulness matters more than feature count alone.

## 6.5 Overfitting the Training Data

**Definition:** Overfitting happens when a model learns the training examples too closely, including accidental patterns and noise, and therefore performs poorly on new examples.

A model can have excellent training performance but still fail to generalize.

**Simple example:** If you meet one dishonest taxi driver, it would be unreasonable to conclude that every taxi driver in that country is dishonest. That would be overgeneralizing from one example. A machine learning model can make a similar mistake by treating accidental patterns in its training data as if they were reliable rules.

### Why does overfitting happen?

- The model is too complex for the amount of available data.
- The training set is too small.
- The data contains too much noise.
- The model learns patterns that occurred by chance rather than meaningful relationships.

### Ways to reduce overfitting

1. **Simplify the model:** Use fewer parameters or a less complex model.
2. **Reduce the number of features:** Remove unhelpful or irrelevant attributes.
3. **Gather more training data:** More representative examples may help the model distinguish real patterns from noise.
4. **Reduce noise:** Correct errors and handle outliers appropriately.
5. **Use regularization:** Constrain the model so it cannot become unnecessarily complex.

### Regularization

**Regularization** means adding constraints that discourage a model from becoming too complex and fitting the training data too closely.

In the chapter's linear-model example, the slope \(\theta_1\) can be constrained to remain small. This limits how freely the line can change to match individual training points. The resulting model may fit the training examples less closely but can perform better on unseen examples.

The strength of this constraint is controlled by a **regularization hyperparameter**:
- A stronger constraint makes the model simpler.
- An excessively strong constraint may make the model too simple to learn the relationship properly.

This is why the amount of regularization must be chosen carefully.

## 6.6 Underfitting the Training Data

**Definition:** Underfitting happens when a model is too simple to learn the important structure in the data.

An underfit model may perform poorly even on its training examples because it cannot represent the real relationship well enough.

### Ways to reduce underfitting

1. Choose a more powerful or flexible model.
2. Provide better features through feature engineering.
3. Reduce the constraints on the model, for example by lowering the regularization strength.

### Overfitting vs. underfitting

| Point | Overfitting | Underfitting |
|---|---|---|
| Model behavior | Learns training details and noise too closely | Fails to learn the important structure |
| Model complexity | Often too complex for the data | Often too simple |
| Training performance | Usually very good | Usually poor |
| Performance on new data | Poor generalization | Poor generalization |
| Possible solution | Simplify, regularize, add data, reduce noise | Use a stronger model, better features, or fewer constraints |

```mermaid
flowchart TD
    A[Choose a model] --> B{Is model complexity suitable?}
    B -->|Too simple| C[Underfitting]
    B -->|Too complex| D[Overfitting]
    B -->|Balanced| E[Learn useful patterns]
    C --> F[Increase model capacity or improve features]
    D --> G[Simplify, regularize, add data, reduce noise]
    F --> A
    G --> A
    E --> H[Better chance of generalizing]
```

The goal is not to fit every training point perfectly. The goal is to learn patterns that remain useful for new examples.

## 6.7 Deployment Issues

A model can be accurate during development and still be difficult to use in a real product.

Possible deployment problems include:
- The model is too large to fit into available memory.
- Predictions are too slow.
- The system cannot handle the required number of users or requests.
- The model is difficult to maintain.
- The deployed system has security vulnerabilities.
- The model becomes outdated because it is not monitored or updated.

A complete ML project therefore involves more than selecting and training an algorithm. Operational work such as deployment, monitoring, updates, and maintenance is often handled by **MLOps** (machine learning operations) teams.

---

# 7. Testing and Validating a Model

A model's performance on its training examples does not tell us reliably how it will perform on new examples. We need to evaluate it on data that was not used to train it.

## 7.1 Training set and test set

Split the available data into separate parts:

- **Training set:** Used to train the model.
- **Test set:** Kept separate and used to estimate how the final model performs on unseen data.

The error on new examples is called the **generalization error** or **out-of-sample error**.

If a model has low training error but high test error, it is likely overfitting the training data.

### Common split

A common starting point is:
- 80% training data.
- 20% test data.

This is a guideline, not a fixed rule. With a very large dataset, a much smaller test percentage may still provide enough examples to estimate performance reliably. For example, 1% of ten million examples is still 100,000 examples.

## 7.2 Why not use the test set for every model decision?

Suppose we train many models and repeatedly select the model that performs best on the test set. Over time, our decisions become adapted to that particular test set.

The test set is no longer acting as an independent final check. The selected model may perform worse on genuinely new examples.

The solution is to use a **validation set** for model selection and hyperparameter tuning, while keeping the test set separate until the end.

## 7.3 Holdout validation

**Holdout validation** means holding aside part of the training data to compare candidate models and settings.

A typical process is:

1. Split the available data into a training set and a test set.
2. Divide the training set into a smaller training portion and a validation set.
3. Train candidate models on the smaller training portion.
4. Compare their performance on the validation set.
5. Select the model and hyperparameters that perform best on validation data.
6. Retrain the selected model using the full training set, including the validation examples.
7. Evaluate the final model on the test set.

```mermaid
flowchart TD
    A[Available data] --> B[Training set]
    A --> C[Test set: keep untouched]
    B --> D[Reduced training portion]
    B --> E[Validation set]
    D --> F[Train candidate models]
    F --> G[Compare on validation set]
    G --> H[Select model and hyperparameters]
    H --> I[Retrain on full training set]
    I --> J[Final evaluation on test set]
    C --> J
```

### Validation set vs. test set

| Validation set | Test set |
|---|---|
| Helps compare models and tune hyperparameters. | Estimates the final model's performance on unseen data. |
| May be checked many times during development. | Should be kept separate from repeated model decisions. |
| Used before final training and testing. | Used for the final evaluation after model selection. |

## 7.4 Choosing the size of the validation set

A validation set that is too small may produce unreliable comparisons. A validation set that is too large leaves too little data for training candidate models.

This creates a trade-off between reliable evaluation and having enough data to train each candidate model.

## 7.5 Repeated cross-validation

One way to reduce dependence on a single validation split is **cross-validation**.

The data is divided into several parts. The model is trained and validated repeatedly, with a different part used for validation each time. The performance results are then averaged.

Advantages:
- Uses several validation portions rather than relying on just one.
- Often provides a more stable estimate of model performance.

Disadvantage:
- Training must be repeated several times, so the total training cost increases.

---

# 8. Data Mismatch and the Train-Dev Set

## 8.1 What is data mismatch?

**Data mismatch** happens when the data used for training comes from a different distribution or environment than the data the model will face in production.

**Example — Flower recognition app:**
- You can download millions of flower images from the web.
- But users of your mobile app will take pictures using their own phones, cameras, distances, backgrounds, and lighting conditions.
- The web images may not represent the pictures the app will actually receive.

The model may learn from the web images but struggle with real app photographs.

## 8.2 Why should validation and test data represent production data?

The validation and test sets should reflect the kind of examples the deployed model is expected to receive. Otherwise, their performance estimates may not answer the question we actually care about.

If representative production-like data is available, it should be separated carefully into validation and test portions. Duplicate or near-duplicate examples should not appear across these sets, because that can make evaluation misleading.

## 8.3 What is a train-dev set?

A **train-dev set** is a held-out portion of the training-domain data. It is useful when we have plenty of source-domain training data but only a smaller amount of data that resembles production.

It helps us distinguish two different problems:

- The model has overfit the training data.
- The training data does not match the real production data.

### How to use the train-dev set

1. Train the model on the source-domain training set (for example, web images).
2. Evaluate it on the **train-dev set**, which comes from the same source domain but was not used for training.
   - If performance is poor here, the model likely overfit the training data. Consider simplifying or regularizing it, collecting more data, or cleaning the data.
3. If performance is good on train-dev, evaluate it on the **development/validation set**, which represents the production domain (for example, mobile-app images).
   - If performance is poor here, the likely issue is data mismatch.
4. Try to make the training data more similar to production data, for example by preprocessing it appropriately or collecting more representative examples.
5. Once the model performs well on train-dev and development data, evaluate it on the untouched test set.

```mermaid
flowchart TD
    A[Train on source-domain training data] --> B[Evaluate on train-dev set]
    B --> C{Is train-dev performance good?}
    C -->|No| D[Likely overfitting]
    D --> E[Simplify or regularize, collect more data, clean data]
    E --> A
    C -->|Yes| F[Evaluate on production-like dev set]
    F --> G{Is dev performance good?}
    G -->|No| H[Likely data mismatch]
    H --> I[Make training data more production-like]
    I --> A
    G -->|Yes| J[Final evaluation on untouched test set]
```

### The four datasets: quick comparison

| Dataset | Purpose | Expected data source |
|---|---|---|
| **Training set** | Fit the model's parameters | Used for learning |
| **Train-dev set** | Check overfitting when source and production data differ | Same domain as training, but held out from training |
| **Development / validation set** | Tune choices and check performance on production-like examples | As close as possible to production data |
| **Test set** | Final estimate of generalization performance | As close as possible to production data; kept separate until final evaluation |

---

# 9. The No Free Lunch Theorem

A model is a simplified representation of the real world. Every model makes assumptions about the data.

For example, choosing a linear model assumes that a straight-line relationship is a reasonable way to represent the connection between the inputs and the target. A different dataset may require a different kind of model.

The **No Free Lunch (NFL) theorem**, as discussed in the chapter, says that without making assumptions about the problem or the data, there is no reason to expect one learning algorithm to be better than every other algorithm across all possible problems.

In simple words:

- There is no single ML model that is always the best.
- A linear model may work well for one dataset.
- A neural network or another model may work better for a different dataset.
- We need reasonable assumptions and careful evaluation to select a suitable model.

In practice, it is not realistic to try every possible model. We choose a small number of reasonable candidates based on our understanding of the problem and compare them using suitable validation methods.

---

# 10. Complete Chapter Summary

Machine learning allows computers to improve at tasks by learning patterns from data instead of relying entirely on manually written rules.

The chapter classifies ML systems in three ways:

1. **Training supervision:** supervised, unsupervised, semi-supervised, self-supervised, and reinforcement learning.
2. **How learning happens over time:** batch learning or online learning.
3. **How the model generalizes:** instance-based learning or model-based learning.

A typical model-based project studies its data, selects a model, trains it by finding suitable parameters, and uses it to make predictions. But good training performance is not enough: the model must generalize to new examples.

The main challenges include too little data, nonrepresentative data, low-quality data, irrelevant features, overfitting, underfitting, and deployment difficulties. A model should be evaluated using separate data. Validation data helps select models and tune hyperparameters; the test set is reserved for final evaluation. When training data does not match production data, a train-dev set can help identify whether the problem is overfitting or data mismatch.

Finally, there is no universally best model. The best choice depends on the problem, the data, the assumptions we make, and the results of careful evaluation.

---

# 11. Important Terms — Quick Glossary

| Term | One-line meaning |
|---|---|
| Machine Learning | Learning patterns from data to improve task performance. |
| Training set | Examples used to teach a model. |
| Training instance | One example in a dataset. |
| Feature | An input variable used to make a prediction. |
| Label / target | The correct answer the model learns to predict. |
| Classification | Predicting a category. |
| Regression | Predicting a numerical value. |
| Clustering | Grouping similar examples without known labels. |
| Dimensionality reduction | Reducing the number of data dimensions while preserving useful information. |
| Feature engineering | Selecting, extracting, or creating useful input features. |
| Anomaly detection | Finding examples that look unusual compared with normal data. |
| Novelty detection | Finding new kinds of examples not represented in a clean training set. |
| Semi-supervised learning | Learning from a mixture of labeled and unlabeled examples. |
| Self-supervised learning | Creating training targets from the data itself. |
| Transfer learning | Reusing knowledge learned on one task for another task. |
| Reinforcement learning | Learning actions through rewards and penalties. |
| Policy | A strategy for selecting actions in reinforcement learning. |
| Batch learning | Training on the available dataset as a whole. |
| Online learning | Updating a model incrementally as data arrives. |
| Out-of-core learning | Learning from data too large to fit in main memory. |
| Learning rate | Controls how quickly an online model adapts to new data. |
| Catastrophic forgetting | Losing important older knowledge while learning new information. |
| Instance-based learning | Making predictions using similarity to stored examples. |
| Model-based learning | Learning a model that captures patterns and predicts new outcomes. |
| Model parameter | A value learned during model training. |
| Hyperparameter | A setting selected before training that controls the learning process or model configuration. |
| Cost / loss function | Measures how bad a model's predictions are; training often tries to minimize it. |
| Inference | Using a trained model to make predictions. |
| Generalization | Performing well on examples not used in training. |
| Overfitting | Learning training details and noise too closely. |
| Underfitting | Using a model too simple to learn the important patterns. |
| Regularization | Constraining a model to reduce unnecessary complexity. |
| Generalization error | Error on new, unseen examples. |
| Validation set | Data used to compare models and tune hyperparameters. |
| Test set | Data reserved for final evaluation. |
| Cross-validation | Repeated training and validation using different data splits. |
| Data mismatch | A difference between training data and production data. |
| Train-dev set | Held-out data from the training domain used to diagnose overfitting when domains differ. |
| Sampling bias | A data-collection method that systematically misrepresents the population. |
| MLOps | Operational practices for deploying, monitoring, and maintaining ML systems. |
| No Free Lunch theorem | No algorithm is best for every possible problem without assumptions. |

---

# 12. Chapter Self-Check

Use these questions to check whether you understand the chapter before moving to Chapter 2.

1. **What is machine learning?**  
   A: A way to make computers learn patterns from data so their performance on a task improves without manually writing every rule.

2. **What are T, E, and P in Tom Mitchell's definition?**  
   A: Task, Experience, and Performance measure.

3. **What is a labeled training set?**  
   A: A collection of training examples that includes the correct answers (labels or targets).

4. **What are the two common supervised learning tasks?**  
   A: Classification and regression.

5. **Name four unsupervised learning tasks.**  
   A: Clustering, dimensionality reduction, anomaly detection, and association rule learning. Visualization is another example discussed in the chapter.

6. **What kind of learning can teach a robot to walk through unfamiliar environments?**  
   A: Reinforcement learning.

7. **What kind of learning can group customers by purchasing behavior?**  
   A: Clustering, an unsupervised learning task.

8. **Is spam detection supervised or unsupervised when emails are provided with spam/not-spam labels?**  
   A: Supervised learning.

9. **What is online learning?**  
   A: Learning incrementally from new examples as they arrive.

10. **What is out-of-core learning?**  
    A: Training on a dataset that cannot fit into the computer's main memory by processing it in portions.

11. **Which approach relies on a similarity measure to make predictions?**  
    A: Instance-based learning.

12. **What is the difference between a model parameter and a hyperparameter?**  
    A: A model parameter is learned during training; a hyperparameter is selected before training to control the model or learning process.

13. **What does a model-based algorithm search for?**  
    A: Suitable model parameters that make the model fit the training data according to a chosen objective, with the goal of generalizing to new examples.

14. **Name four major ML challenges.**  
    A: Insufficient training data, nonrepresentative data, poor-quality data, irrelevant features, overfitting, underfitting, and deployment issues are all covered in the chapter.

15. **What is overfitting, and how can it be reduced?**  
    A: Overfitting is learning the training examples too closely and failing on new data. It can be reduced by simplifying or regularizing the model, collecting more data, and reducing noise.

16. **What is a test set?**  
    A: A separate set of examples used to estimate the final model's performance on unseen data.

17. **What is the purpose of a validation set?**  
    A: To compare candidate models and select hyperparameters without repeatedly using the test set.

18. **What is a train-dev set?**  
    A: A held-out set from the same domain as the training data. It helps tell whether poor performance is caused by overfitting or by a mismatch between training and production data.

19. **What can go wrong if hyperparameters are tuned using the test set?**  
    A: Decisions become adapted to that test set, so its score may no longer provide an unbiased estimate of performance on genuinely new data.

---

## Final revision checklist

Before moving on, make sure you can explain these without looking at the notes:

- [ ] Definition of ML and the T–E–P framework.
- [ ] Why ML can be better than manually written rules.
- [ ] Classification vs. regression.
- [ ] All five supervision categories.
- [ ] Batch vs. online learning, including out-of-core learning and learning rate.
- [ ] Instance-based vs. model-based learning.
- [ ] Features, labels, targets, model parameters, and hyperparameters.
- [ ] Overfitting vs. underfitting and the role of regularization.
- [ ] Training, validation, test, and train-dev sets.
- [ ] Data mismatch and the No Free Lunch theorem.

---

## Source

Aurélien Géron, *Hands-On Machine Learning with Scikit-Learn and PyTorch: Concepts, Tools, and Techniques to Build Intelligent Systems*, O'Reilly Media, First Edition, 2025. Chapter 1: “The Machine Learning Landscape,” printed pages 3–39.

These notes are an original learning aid. Use the book for its full explanations, original figures, and additional context.
