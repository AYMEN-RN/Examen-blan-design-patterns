# Réseau de neurones et Design Patterns

Projet académique Java 17 illustrant **sept Design Patterns** dans une implémentation pédagogique de réseau de neurones entièrement connecté, sans bibliothèque de Machine Learning.

> **Documentation détaillée** : [rapport technique](docs\rapport.pdf) · [diagrammes UML](docs\diagramme_de_class.png)

---

## Diagramme de classes

Voici le diagramme de classes détaillé du modèle implémenté :

![Diagramme de classes du réseau de neurones](docs\diagramme_de_class.png)

Ce diagramme illustre l'architecture du projet, mettant en évidence les relations entre les différentes classes et l'application des Design Patterns.

## 1. Présentation et objectifs

L'objectif est de montrer comment des patterns classiques structurant un projet réel peuvent coexister dans une même application Java :

- **Strategy** pour les fonctions d'activation ;
- **Adapter** pour intégrer une ancienne API d'activation ;
- **State** pour le cycle de vie du réseau ;
- **Observer** pour notifier un tableau de bord ;
- **Decorator** pour enrichir une couche sans la modifier ;
- **Logging Aspect** pour la journalisation transversale ;
- **Security Aspect** pour le contrôle d'accès par rôles.

Le projet ne cherche **pas** à entraîner réellement un réseau de neurones. Il implémente la structure, la propagation avant, les règles d'état, les notifications, les décorateurs et les aspects. Le hook `doTraining(...)` est volontairement un **no-op pédagogique** : aucun poids n'est appris, aucune backpropagation n'est réalisée.

### Ce qui est réellement implémenté

| Domaine | Contenu |
|---|---|
| Structure | Couches entièrement connectées, neurones, connexions pondérées, biais |
| Propagation | Calcul `S = Σ(xᵢ·wᵢ) + b`, puis `activation(S)` |
| Cycle de vie | `CONSTRUCTION → TRAINING → TRAINED` |
| Prédiction | Autorisée uniquement en état `TRAINED` |
| Extensions | Stratégies d'activation, adapter legacy, décorateurs de couche |
| AOP | Journalisation et contrôle d'accès via proxies Spring |
| Tests | 191 tests JUnit 5, sans framework de mock |

---

## 2. Technologies utilisées

| Technologie | Version / usage |
|---|---|
| Java | 17 (`maven.compiler.release=17`) |
| Maven | 3.9.x |
| JUnit 5 | 5.10.3 |
| Spring Context | 6.1.14, sans Spring Boot |
| Spring AOP | 6.1.14 |
| AspectJ Weaver | 1.9.22, pour les annotations `@Aspect` |
| Journalisation | `java.util.logging` (JUL) |
| Interface graphique | Aucune : démonstration console |

Aucune bibliothèque de Machine Learning (TensorFlow, DL4J, Weka, etc.) n'est utilisée. Les calculs sont réalisés avec les types Java standards.

---

## 3. Architecture générale et packages

```text
neural-network/
├── pom.xml
├── README.md
├── docs/
│   ├── rapport.md
│   └── uml.md
└── src/
    ├── main/java/com/example/neuralnetwork/
    │   ├── Main.java
    │   ├── activation/       Strategy + Adapter
    │   ├── aop/              LoggingAspect, SecurityAspect
    │   ├── config/           configuration Spring AOP et démo
    │   ├── connection/       Connection
    │   ├── exception/        hiérarchie d'exceptions métier
    │   ├── layer/            Layer, AbstractLayer, couches, décorateurs
    │   ├── model/            NeuralNetwork
    │   ├── neuron/           Neuron
    │   ├── observer/         Observer, événement, Dashboard
    │   ├── security/         @Secured, contexte, ThreadLocal
    │   └── state/            State, états concrets, enum
    └── test/java/com/example/neuralnetwork/
        ├── activation/
        ├── aop/
        ├── connection/
        ├── integration/
        ├── layer/
        ├── model/
        ├── neuron/
        ├── observer/
        └── security/
```

### Rôle des packages

- **`model`** : agrégat central `NeuralNetwork` (câblage, état, observers, propagation).
- **`layer`** : abstraction `Layer`, couches concrètes et décorateurs.
- **`neuron` / `connection`** : briques de calcul et liens pondérés.
- **`activation`** : stratégies d'activation et adaptation de l'API legacy.
- **`state`** : machine à états du cycle de vie.
- **`observer`** : sujet observé, événement immuable, observateur concret.
- **`security`** : annotation, contexte immuable, stockage `ThreadLocal`.
- **`aop`** : aspects Spring.
- **`config`** : câblage Spring sans Spring Boot.
- **`exception`** : exceptions métier explicites.

Le domaine (`model`, `layer`, `neuron`, `connection`, `state`, `observer`, `activation`) ne dépend pas de Spring. Seuls `aop`, `config` et `Main` dépendent de Spring.

---

## 4. Modèle de réseau neuronal

### 4.1 Structure

Un `NeuralNetwork` est une suite ordonnée de `Layer` :

- première couche : `InputLayer` (pass-through) ;
- couches intermédiaires : `HiddenLayer` ;
- dernière couche : `OutputLayer`.

Chaque neurone d'une couche est connecté à **tous** les neurones de la couche suivante par une `Connection`. Le poids est compris dans `[0, 1]` et vaut `0.5` par défaut. Le biais initial est `0.0`.

### 4.2 Calcul d'un neurone

Pour un neurone recevant les sorties `xᵢ` pondérées par `wᵢ`, avec un biais `b` :

```text
S = Σ(xᵢ · wᵢ) + b
sortie = activation(S)
```

La couche d'entrée ne calcule pas d'activation : elle recopie les valeurs fournies via `setInputs(...)`.

### 4.3 Cycle de vie

```text
CONSTRUCTION ──train()/fit()──► TRAINING ──fin du hook──► TRAINED
```

- `train(...)` et `fit(...)` sont équivalents et ne sont autorisés qu'en `CONSTRUCTION`.
- Les données sont validées **avant** toute transition.
- Le hook `doTraining(...)` s'exécute pendant l'état `TRAINING`.
- `predict(...)` n'est autorisé qu'en `TRAINED`.
- Aucun ré-entraînement silencieux n'est possible : une fois `TRAINED`, `train`/`fit` lèvent `InvalidNetworkStateException`.

### 4.4 `doTraining` : un hook no-op

```java
protected void doTraining(double[][] inputs, double[][] targets) {
    // no-op : simulation / hook d'extension, pas un apprentissage réel.
}
```

Cette méthode est un **point d'extension** : elle peut être surchargée pour brancher un algorithme réel, mais la version fournie ne modifie aucun poids et ne réalise **aucun apprentissage**. Les tests vérifient ce comportement de simulation, pas une capacité d'apprentissage.

---

## 5. Les sept Design Patterns

### 5.1 Strategy — fonctions d'activation

**Problème** : un neurone doit pouvoir utiliser différentes fonctions d'activation sans multiplier les conditions ni modifier sa classe.

**Participants** :
- `ActivationFunction` : stratégie abstraite (`double apply(double)`) ;
- `SigmoidActivation`, `ReLUActivation`, `IdentityActivation` : stratégies concrètes ;
- `Neuron` : contexte, détient une stratégie et l'appelle dans `propagate()`.

**Fonctionnement** : `Neuron` ne dépend que de `ActivationFunction`. La stratégie peut être changée à l'exécution via `setActivation(...)`.

```java
public double propagate() {
    double output = activation.apply(weightedSum());
    this.output = output;
    return output;
}
```

**Exemple** : `Main` configure les neurones cachés avec `ReLUActivation` et la couche de sortie avec `SigmoidActivation`.

**Limite** : le contrat est **scalaire** (`double -> double`). Une activation vectorielle comme **SoftMax** n'est donc pas implémentée : elle nécessiterait de normaliser l'ensemble des sorties d'une couche, ce qui sort du contrat par neurone.

### 5.2 Adapter — intégration de l'API legacy

**Problème** : une ancienne interface `LegacyActivation` expose `float activate(float)`, incompatible avec `ActivationFunction.apply(double)`.

**Participants** :
- `LegacyActivation` : interface legacy (adaptee) ;
- `LegacyStepActivation` : implémentation legacy ;
- `LegacyActivationAdapter` : adaptateur objet ;
- `ActivationFunction` : interface moderne attendue par `Neuron`.

**Fonctionnement** : l'adaptateur convertit `double → float`, délègue à `legacy.activate(...)`, puis reconvertit `float → double`. Le code legacy n'est pas modifié.

```java
@Override
public double apply(double x) {
    float result = legacy.activate((float) x);
    return result;
}
```

**Exemple** : `Main` affecte un `LegacyActivationAdapter(new LegacyStepActivation())` au premier neurone caché.

**Limite** : perte de précision due au passage en `float` ; l'adaptation est unidirectionnelle et ne modernise pas l'API legacy.

### 5.3 State — cycle de vie du réseau

**Problème** : les autorisations dépendent de l'état (`predict` interdit avant entraînement, `train` interdit après, etc.). Des booléens ou des `if` dispersés rendraient les règles fragiles.

**Participants** :
- `NetworkState` : interface d'état ;
- `ConstructionState`, `TrainingState`, `TrainedState` : états concrets (singletons) ;
- `NetworkStateType` : enum des états ;
- `NeuralNetwork` : contexte, centralise les transitions dans `transitionTo(...)`.

**Fonctionnement** : chaque état répond à `canTrain()`, `canFit()`, `canPredict()` et `canTransitionTo(target)`. Le contexte applique la transition, puis notifie les observers.

```java
private void transitionTo(NetworkStateType target) {
    NetworkStateType previous = state.type();
    if (previous == target) {
        return;
    }
    if (!state.canTransitionTo(target)) {
        throw new InvalidNetworkStateException(
                "Transition interdite : " + previous + " -> " + target);
    }
    this.state = NetworkState.forType(target);
    notifyStateChanged(previous, target);
}
```

**Exemple** : `train` et `fit` effectuent `CONSTRUCTION → TRAINING → TRAINED` ; `predict` n'est autorisé qu'en `TRAINED`.

**Limite** : pas d'état `FAILED`, pas de ré-entraînement, pas de sauvegarde/restauration d'état.

### 5.4 Observer — notifications du tableau de bord

**Problème** : notifier des composants (tableau de bord, logs, UI) lors des changements d'état sans coupler le réseau à ces composants.

**Participants** :
- `NetworkObserver` : observateur abstrait ;
- `Dashboard` : observateur concret qui enregistre les événements ;
- `NeuralNetwork` : sujet qui maintient la liste des observateurs ;
- `NetworkEvent` : événement immuable `(previous, current, sequence)`.

**Fonctionnement** : `subscribe`/`unsubscribe` gèrent une `CopyOnWriteArrayList`. Après une transition réelle, `notifyStateChanged` crée un `NetworkEvent` et notifie chaque observateur. Les exceptions `RuntimeException` d'un observateur sont isolées.

```java
NetworkEvent event = new NetworkEvent(previous, current, ++eventSequence);
for (NetworkObserver observer : observers) {
    try {
        observer.onStateChanged(event);
    } catch (RuntimeException ignored) {
        // Un observateur défaillant ne compromet pas la transition.
    }
}
```

**Exemple** : `Main` inscrit un `Dashboard` et affiche les deux transitions `CONSTRUCTION → TRAINING` et `TRAINING → TRAINED`.

**Limite** : notifications synchrones, pas de bus d'événements, pas de persistance ; les erreurs d'observateurs sont volontairement avalées.

### 5.5 Decorator — enrichissement des couches

**Problème** : ajouter la normalisation ou le monitoring d'une couche sans modifier `InputLayer`, `HiddenLayer` ou `OutputLayer`.

**Participants** :
- `Layer` : composant ;
- `AbstractLayer` et ses sous-classes : composants concrets ;
- `LayerDecorator` : décorateur de base qui délègue tout le contrat ;
- `NormalizationDecorator`, `MonitoringDecorator` : décorateurs concrets.

**Fonctionnement** : `LayerDecorator` conserve un `Layer delegate` et délègue `name()`, `size()`, `neurons()`, `outputs()` et `forward()`. Les décorateurs concrèts surchargent seulement `forward()`.

```java
@Override
public double[] forward() {
    forwardCalls++;
    double[] result = delegate().forward();
    lastOutputs = result.clone();
    return result;
}
```

`NormalizationDecorator` applique une normalisation L2 (`yᵢ = xᵢ / ‖x‖₂`), réécrit les valeurs dans les neurones et laisse le vecteur nul inchangé. `MonitoringDecorator` compte les appels à `forward()` et conserve une copie défensive des dernières sorties.

**Exemple** : `DemoConfig` empile `MonitoringDecorator(NormalizationDecorator(HiddenLayer))`. L'ordre est significatif : le monitoring observe ici les sorties **normalisées**.

**Limite** : l'ordre d'empilement change le résultat observé ; les décorateurs ne sont pas thread-safe ; la normalisation modifie la sémantique des sorties.

### 5.6 Logging Aspect — journalisation transversale

**Problème** : journaliser les appels métier sans polluer `NeuralNetwork` avec du code de logging.

**Participants** :
- `LoggingAspect` : aspect `@Aspect` avec `@Around` ;
- `AspectsConfig` : active `@EnableAspectJAutoProxy` et déclare les aspects ;
- `NeuralNetwork` : cible des pointcuts `train`, `fit`, `predict`.

**Fonctionnement** : l'aspect mesure la durée avec `System.nanoTime()`, journalise via JUL, puis retourne le résultat ou relance l'exception **inchangée**. Succès en `INFO`, échec en `WARNING`.

```java
@Around("businessOperations()")
public Object logBusinessOperation(ProceedingJoinPoint joinPoint) throws Throwable {
    long start = System.nanoTime();
    try {
        Object result = joinPoint.proceed();
        log(Level.INFO, successMessage(joinPoint, System.nanoTime() - start, result));
        return result;
    } catch (Throwable failure) {
        log(Level.WARNING, failureMessage(joinPoint, System.nanoTime() - start, failure));
        throw failure;
    }
}
```

**Exemple** : `Main` affiche les lignes `[AOP]` pour les succès et les refus de sécurité.

**Limite** : Spring AOP fonctionne par **proxies**. Les appels directs sur l'objet cible, les auto-invocations `this`, les méthodes `private`/`static`, les constructeurs et les éléments `final` ne sont pas interceptés. Les couches et neurones n'étant pas des beans Spring, `Layer.forward()` et `Neuron.propagate()` ne sont pas journalisés.

### 5.7 Security Aspect — contrôle d'accès par rôles

**Problème** : vérifier les rôles avant l'exécution de certaines méthodes métier, sans mélanger sécurité et logique de réseau.

**Participants** :
- `@Secured(roles = {...})` : annotation runtime sur méthode ;
- `SecurityAspect` : aspect `@Around("@annotation(secured)")` ;
- `SecurityContext` : utilisateur + rôles immuables ;
- `SecurityContextHolder` : stockage `ThreadLocal` avec `clear()` et helpers `callAs`/`runAs` ;
- `AuthenticationRequiredException`, `AccessDeniedException` : refus explicites.

**Fonctionnement** : l'aspect exige un contexte authentifié, puis au moins un rôle autorisé. En cas de refus, l'exception est levée **avant** `proceed()`. `train` et `fit` sont annotés `@Secured(roles = {"ADMIN", "DATA_SCIENTIST"})` ; `predict` reste volontairement ouvert.

```java
SecurityContext context = SecurityContextHolder.getContext()
        .orElseThrow(() -> new AuthenticationRequiredException(...));

if (!context.hasAnyRole(allowedRoles)) {
    throw new AccessDeniedException(...);
}
return joinPoint.proceed();
```

**Exemple** : `Main` montre le refus sans authentification, le refus avec le rôle `USER`, puis l'accès avec `DATA_SCIENTIST`. Le contexte est installé via `callAs`/`runAs` et nettoyé dans un `finally`.

**Limite** : sécurité **pédagogique** et simulée :
- pas de Spring Security, pas de mot de passe, pas de stockage réel d'utilisateurs ;
- `ThreadLocal` non propagé automatiquement entre threads ;
- seuls les appels via le proxy Spring sont contrôlés ;
- les rôles sont sensibles à la casse ;
- `predict` n'est pas protégé.

---

## 6. Classes participantes et rôles

| Pattern | Classes principales | Rôle |
|---|---|---|
| Strategy | `ActivationFunction`, `SigmoidActivation`, `ReLUActivation`, `IdentityActivation`, `Neuron` | Stratégies interchangeables par neurone |
| Adapter | `LegacyActivation`, `LegacyStepActivation`, `LegacyActivationAdapter`, `ActivationFunction` | Adaptation de l'API `float` legacy |
| State | `NetworkState`, `ConstructionState`, `TrainingState`, `TrainedState`, `NetworkStateType`, `NeuralNetwork` | Cycle de vie et autorisations |
| Observer | `NetworkObserver`, `Dashboard`, `NetworkEvent`, `NeuralNetwork` | Notifications de transitions |
| Decorator | `Layer`, `AbstractLayer`, `LayerDecorator`, `NormalizationDecorator`, `MonitoringDecorator` | Enrichissement des couches |
| Logging Aspect | `LoggingAspect`, `AspectsConfig`, `NeuralNetwork` | Journalisation des appels métier |
| Security Aspect | `Secured`, `SecurityAspect`, `SecurityContext`, `SecurityContextHolder`, exceptions | Contrôle d'accès par rôles |

### Autres classes structurantes

- `Connection` : lien orienté source → destination, poids validé dans `[0, 1]`.
- `Neuron` : biais, activation, connexions entrantes/sortantes, `weightedSum()` et `propagate()`.
- `InputLayer`, `HiddenLayer`, `OutputLayer` : couches concrètes.
- `AopConfig`, `DemoConfig`, `AspectsConfig` : câblage Spring.
- `NeuralNetworkException` et ses sous-classes : erreurs métier explicites.
- `Main` : démonstration exécutable des sept patterns.

---

## 7. Installation et compilation

### Prérequis

- JDK 17 ;
- Maven 3.9 ou supérieur.

### Vérification

```bash
java -version
mvn -version
```

### Compilation

```bash
cd neural-network
mvn clean compile
```

### Construction du JAR

```bash
mvn clean package
```

Le JAR est produit dans `target/neural-network-1.0.0-SNAPSHOT.jar`. Il n'est pas configuré comme exécutable autonome (`java -jar`) ; l'exécution passe par le plugin Maven `exec-maven-plugin`.

---

## 8. Exécution de la démonstration

```bash
mvn -q compile exec:java
```

La classe `Main` :

1. crée un contexte Spring à partir de `DemoConfig` ;
2. obtient le réseau **3-5-2** et le décorateur de monitoring depuis le contexte ;
3. inscrit un `Dashboard` ;
4. configure les activations (ReLU, Sigmoid, Adapter legacy) ;
5. tente `predict` avant entraînement (refus attendu) ;
6. tente `train` sans authentification puis avec le rôle `USER` (refus attendus) ;
7. entraîne avec `DATA_SCIENTIST` via `SecurityContextHolder.callAs(...)` ;
8. affiche les événements du `Dashboard`, la prédiction et les informations de décoration ;
9. vérifie que le contexte de sécurité a été nettoyé.

Extrait de sortie :

```text
[RESEAU] couches : [input(3), hidden(5), output(2)]
[RESEAU] etat initial -> CONSTRUCTION
[DECORATOR] couche cachee -> MonitoringDecorator -> NormalizationDecorator

[STATE] predict avant entrainement :
  refus attendu -> predict interdit en etat CONSTRUCTION...

[SECURITY] tentatives d'entrainement :
  sans authentification -> ... aucun utilisateur authentifie
  role USER -> ... roles autorises [ADMIN, DATA_SCIENTIST], roles possedes [USER]
  contexte autorise -> SecurityContext{username='alice', roles=[DATA_SCIENTIST]}
  contexte apres callAs -> Optional.empty
  etat apres entrainement -> TRAINED

[OBSERVER] Dashboard
  #1 : CONSTRUCTION -> TRAINING
  #2 : TRAINING -> TRAINED

[DECORATOR] prediction apres entrainement :
  sortie du reseau -> [0.7526875666658471, 0.7526875666658471]
  appels forward() observes -> 2
  neurones de la couche cachee -> 5

[SECURITY] authentifie apres nettoyage -> false
```

---

## 9. Exécution des tests

```bash
mvn clean test
```

Résultat attendu :

```text
Tests run: 191, Failures: 0, Errors: 0, Skipped: 0
BUILD SUCCESS
```

Répartition :

| Catégorie | Tests |
|---|---:|
| Activation (Strategy + Adapter) | 37 |
| Connection | 9 |
| Layer + Decorator | 29 |
| Model (NeuralNetwork, State, Observer, Decorator) | 59 |
| Neuron | 10 |
| Observer (Dashboard) | 5 |
| Security (contexte + holder) | 13 |
| AOP (Logging + Security) | 21 |
| Intégration | 8 |
| **Total** | **191** |

Les tests couvrent les contrats, les cas limites, les erreurs, les transitions, les notifications, les décorateurs, les proxies Spring et l'intégration des patterns. Ils ne constituent **pas** une preuve d'apprentissage réel : `doTraining` reste un no-op.

---

## 10. Exemple d'utilisation

```java
try (AnnotationConfigApplicationContext context =
             new AnnotationConfigApplicationContext(DemoConfig.class)) {

    NeuralNetwork network = context.getBean(NeuralNetwork.class);
    Dashboard dashboard = new Dashboard();
    network.subscribe(dashboard);

    double[][] inputs = {
            {1.0, 0.0, 0.0},
            {0.0, 1.0, 0.0},
            {0.0, 0.0, 1.0}
    };
    double[][] targets = {
            {1.0, 0.0},
            {0.0, 1.0},
            {0.0, 0.0}
    };

    SecurityContextHolder.callAs(
            new SecurityContext("alice", Set.of("DATA_SCIENTIST")),
            () -> {
                network.train(inputs, targets);
                return null;
            });

    double[] output = network.predict(new double[]{0.2, 0.5, 0.9});
    System.out.println(Arrays.toString(output));
    System.out.println(dashboard.report());
} finally {
    SecurityContextHolder.clear();
}
```

Points importants :

- le réseau est obtenu depuis le contexte Spring : les aspects s'appliquent ;
- `train` doit être appelé avec un contexte de sécurité autorisé ;
- `predict` n'est possible qu'après l'entraînement ;
- le contexte de sécurité est toujours nettoyé.

---

## 11. Limites et choix techniques

### Limites fonctionnelles

- **Aucun apprentissage réel** : `doTraining` est un hook no-op ; les poids restent à leur valeur initiale (`0.5` par défaut).
- **Pas de backpropagation**, pas de descente de gradient, pas de jeux de données réels.
- **Poids contraints dans `[0, 1]`** : choix pédagogique de `Connection`, différent des réseaux usuels.
- **Pas de SoftMax** : le contrat `ActivationFunction` est scalaire (`double -> double`) ; SoftMax est une opération vectorielle par couche.
- **Pas de persistance** : aucun état sauvegardé/chargé.
- **Pas de ré-entraînement** : une fois `TRAINED`, le réseau refuse `train`/`fit`.

### Limites AOP

- Spring AOP est basé sur des **proxies** : seuls les appels via le proxy sont interceptés.
- Les auto-invocations (`this.methode()`), les appels directs sur l'objet cible, les méthodes `private`/`static`, les constructeurs et les classes/méthodes `final` échappent aux aspects.
- `NeuralNetwork` est volontairement non `final` et ses méthodes métier sont surchargeables pour permettre le proxy CGLIB.
- Le logging est limité à `NeuralNetwork.train/fit/predict`. Les couches et neurones ne sont pas des beans Spring, donc `Layer.forward()` et `Neuron.propagate()` ne sont pas journalisés.
- `LoggingAspect` (`@Order(1)`) entoure `SecurityAspect` (`@Order(2)`) : les refus de sécurité sont donc journalisés en `FAILURE`.

### Limites de sécurité

- Authentification **simulée** : aucun mot de passe, aucune vérification d'identité, aucun stockage d'utilisateurs.
- `SecurityContextHolder` repose sur un `ThreadLocal` : nettoyage explicite requis, pas de propagation automatique entre threads.
- Les rôles sont de simples chaînes sensibles à la casse.
- `predict` reste volontairement non protégé.
- Ce mécanisme n'est **pas** Spring Security et ne doit pas être utilisé en production.

### Choix architecturaux

- Séparation nette entre domaine et infrastructure Spring.
- Transitions d'état centralisées dans `NeuralNetwork.transitionTo(...)`, jamais dispersées dans les états.
- Événement `NetworkEvent` immuable, sans référence au réseau.
- Décorateurs qui partagent les **mêmes neurones** que la couche décorée, préservant le câblage.
- Configuration Spring découpée : `AspectsConfig` (infrastructure AOP), `AopConfig` (réseau de test 2-2-1), `DemoConfig` (réseau 3-5-2 de démonstration).
- Exceptions métier hiérarchisées sous `NeuralNetworkException`.
- Tests unitaires et d'intégration sans mock, avec de vrais proxies Spring pour les aspects.
