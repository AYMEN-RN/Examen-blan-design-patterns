# Rapport technique — Réseau de neurones et Design Patterns

> **Navigation** : [README](../README.md) · [Diagrammes UML](uml.md)

## Introduction

Ce rapport documente l'implémentation réelle du projet `neural-network`. Il ne décrit pas une architecture théorique : chaque pattern présenté correspond à des classes, des interfaces et des tests présents dans le dépôt.

Le projet est un support pédagogique d'examen. Il illustre la coexistence de sept Design Patterns dans une application Java 17 :

1. **Strategy** — fonctions d'activation interchangeables ;
2. **Adapter** — intégration d'une API legacy ;
3. **State** — cycle de vie du réseau ;
4. **Observer** — notifications de transitions ;
5. **Decorator** — enrichissement des couches ;
6. **Logging Aspect** — journalisation transversale ;
7. **Security Aspect** — contrôle d'accès par rôles.

> **Point essentiel** : le réseau ne réalise **pas** d'apprentissage réel. `doTraining(...)` est un hook no-op. Les tests vérifient la structure, la propagation avant, les états, les notifications, les décorateurs et les aspects, pas une capacité d'apprentissage.

---

## 1. Strategy — fonctions d'activation

### 1.1 Problème à résoudre

Un neurone doit pouvoir utiliser plusieurs fonctions d'activation (identité, sigmoïde, ReLU, etc.) sans :

- modifier la classe `Neuron` à chaque ajout ;
- introduire des `if`/`switch` sur un type d'activation ;
- dupliquer la logique de propagation.

### 1.2 Pourquoi Strategy

Le comportement d'activation est un algorithme interchangeable. Le pattern Strategy permet de déléguer ce comportement à une abstraction, de le changer à l'exécution et d'ajouter de nouvelles fonctions sans toucher au contexte (`Neuron`).

### 1.3 Participants

| Rôle | Classe / interface |
|---|---|
| Strategy | `ActivationFunction` |
| ConcreteStrategy | `IdentityActivation`, `SigmoidActivation`, `ReLUActivation` |
| Context | `Neuron` |
| Client | `AbstractLayer`, `NeuralNetwork`, `Main` |

### 1.4 Fonctionnement

`ActivationFunction` est une interface fonctionnelle scalaire :

```java
@FunctionalInterface
public interface ActivationFunction {
    double apply(double weightedSum);
}
```

`Neuron` détient une stratégie et l'applique à la somme pondérée :

```java
public double propagate() {
    double output = activation.apply(weightedSum());
    this.output = output;
    return output;
}
```

La stratégie peut être remplacée à tout moment :

```java
public void setActivation(ActivationFunction activation) {
    this.activation = Objects.requireNonNull(activation, "activation ne peut pas etre null");
}
```

### 1.5 Exemple concret dans le projet

`Main` configure les neurones cachés avec `ReLUActivation` et la couche de sortie avec `SigmoidActivation`. `DemoConfig` fournit une couche cachée et une couche de sortie en sigmoïde. Les tests `ActivationStrategyTest` vérifient qu'un neurone peut changer de stratégie dynamiquement et que la propagation du réseau utilise bien la stratégie de chaque neurone.

### 1.6 Avantages

- Ajout d'une fonction d'activation sans modifier `Neuron`.
- Choix de la stratégie par neurone, pas seulement par couche.
- Testabilité : chaque stratégie est testée indépendamment.
- Respect du principe ouvert/fermé.

### 1.7 Limites

- Le contrat est **scalaire** (`double -> double`). Une opération vectorielle comme **SoftMax** ne peut pas être exprimée par cette interface : elle nécessite de normaliser l'ensemble des sorties d'une couche. SoftMax n'est donc **pas implémenté**.
- Aucun mécanisme de sérialisation/désérialisation des stratégies.
- Les stratégies fournies ne sont pas paramétrables (pas de pente, pas de température).

---

## 2. Adapter — intégration de l'API legacy

### 2.1 Problème à résoudre

Une ancienne interface d'activation existe :

```java
public interface LegacyActivation {
    float activate(float input);
}
```

Elle est incompatible avec `ActivationFunction.apply(double)`. La modifier casserait le code legacy ; l'utiliser directement dans `Neuron` ferait fuiter l'ancienne API dans tout le domaine.

### 2.2 Pourquoi Adapter

Le pattern Adapter (variante objet) permet de faire collaborer deux interfaces incompatibles sans modifier ni l'une ni l'autre. L'adaptateur implémente le contrat moderne et délègue à l'ancien composant.

### 2.3 Participants

| Rôle | Classe / interface |
|---|---|
| Target | `ActivationFunction` |
| Adaptee | `LegacyActivation`, `LegacyStepActivation` |
| Adapter | `LegacyActivationAdapter` |
| Client | `Neuron` |

### 2.4 Fonctionnement

```java
public final class LegacyActivationAdapter implements ActivationFunction {

    private final LegacyActivation legacy;

    public LegacyActivationAdapter(LegacyActivation legacy) {
        this.legacy = Objects.requireNonNull(legacy, "legacy ne peut pas etre null");
    }

    @Override
    public double apply(double x) {
        float result = legacy.activate((float) x);
        return result;
    }
}
```

L'adaptateur :

1. convertit `double` en `float` ;
2. appelle `legacy.activate(...)` ;
3. reconvertit le résultat `float` en `double`.

### 2.5 Exemple concret dans le projet

`LegacyStepActivation` implémente la fonction seuil historique :

```java
@Override
public float activate(float input) {
    return input >= 0.0f ? 1.0f : 0.0f;
}
```

`Main` affecte un `LegacyActivationAdapter(new LegacyStepActivation())` au premier neurone caché. `LegacyActivationAdapterTest` vérifie la délégation, les conversions, les résultats numériques et l'utilisation dans `Neuron.propagate()`.

### 2.6 Avantages

- Le code legacy reste inchangé.
- `Neuron` ne dépend que de `ActivationFunction`.
- L'adaptation est localisée et testable.
- Permet de réutiliser une bibliothèque ancienne sans la réécrire.

### 2.7 Limites

- Perte de précision due au passage en `float`.
- Adaptation unidirectionnelle : on n'adapte pas `ActivationFunction` vers `LegacyActivation`.
- L'adaptateur ne corrige pas les limitations de l'API legacy.

---

## 3. State — cycle de vie du réseau

### 3.1 Problème à résoudre

Les opérations autorisées dépendent de l'état du réseau :

- en `CONSTRUCTION`, on peut entraîner mais pas prédire ;
- en `TRAINING`, on ne peut ni entraîner ni prédire ;
- en `TRAINED`, on peut prédire mais pas ré-entraîner.

Des booléens ou des `if` dispersés rendraient ces règles difficiles à maintenir et faciles à contourner.

### 3.2 Pourquoi State

Le pattern State encapsule le comportement associé à chaque état dans une classe dédiée. Le contexte (`NeuralNetwork`) délègue les questions d'autorisation à l'état courant et centralise les transitions.

### 3.3 Participants

| Rôle | Classe / interface |
|---|---|
| State | `NetworkState` |
| ConcreteState | `ConstructionState`, `TrainingState`, `TrainedState` |
| Context | `NeuralNetwork` |
| Enum | `NetworkStateType` |

### 3.4 Fonctionnement

Chaque état répond à quatre questions :

```java
public interface NetworkState {
    NetworkStateType type();
    boolean canTrain();
    boolean canFit();
    boolean canPredict();
    boolean canTransitionTo(NetworkStateType target);
}
```

Exemple pour `ConstructionState` :

```java
@Override
public boolean canTrain() {
    return true;
}

@Override
public boolean canPredict() {
    return false;
}

@Override
public boolean canTransitionTo(NetworkStateType target) {
    return target == NetworkStateType.TRAINING;
}
```

Le contexte centralise la transition :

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

L'entraînement suit toujours le cycle complet :

```java
private void runTraining(String operation, double[][] inputs, double[][] targets) {
    if (!state.canTrain()) {
        throw new InvalidNetworkStateException(...);
    }
    validateTrainingData(inputs, targets);

    transitionTo(NetworkStateType.TRAINING);
    doTraining(inputs, targets);
    transitionTo(NetworkStateType.TRAINED);
}
```

### 3.5 Exemple concret dans le projet

- `train` et `fit` effectuent `CONSTRUCTION → TRAINING → TRAINED`.
- `predict` lève `InvalidNetworkStateException` en `CONSTRUCTION` et en `TRAINING`.
- `predict` n'est autorisé qu'en `TRAINED`.
- `NeuralNetworkStateTest` vérifie les capacités de chaque état, l'absence de raccourci `CONSTRUCTION → TRAINED`, l'exécution du hook en `TRAINING` et le refus des transitions incohérentes.

### 3.6 Avantages

- Règles d'autorisation explicites et localisées.
- Transitions centralisées et validées.
- Ajout d'un état possible sans modifier les autres états.
- Meilleure lisibilité que des booléens.

### 3.7 Limites

- Pas d'état `FAILED` : si `doTraining` lève une exception, le réseau reste en `TRAINING` et aucune transition de secours n'est définie.
- Pas de ré-entraînement après `TRAINED`.
- Pas de persistance/restauration de l'état.
- `doTraining` est un no-op : l'état `TRAINING` est traversé, mais aucun apprentissage n'a lieu.

---

## 4. Observer — notifications de transitions

### 4.1 Problème à résoudre

Le réseau doit informer des composants (tableau de bord, journal, interface) lorsqu'il change d'état, sans les connaître concrètement et sans les coupler à `NeuralNetwork`.

### 4.2 Pourquoi Observer

Observer permet à un sujet de notifier une collection d'observateurs via une abstraction. Le sujet ne dépend que de l'interface `NetworkObserver` ; les observateurs concrets peuvent être ajoutés ou retirés dynamiquement.

### 4.3 Participants

| Rôle | Classe / interface |
|---|---|
| Subject | `NeuralNetwork` |
| Observer | `NetworkObserver` |
| ConcreteObserver | `Dashboard` |
| Event | `NetworkEvent` |

### 4.4 Fonctionnement

`NeuralNetwork` maintient une `CopyOnWriteArrayList<NetworkObserver>` :

```java
public void subscribe(NetworkObserver observer) {
    Objects.requireNonNull(observer, "observer ne peut pas etre null");
    observers.addIfAbsent(observer);
}

public boolean unsubscribe(NetworkObserver observer) {
    Objects.requireNonNull(observer, "observer ne peut pas etre null");
    return observers.remove(observer);
}
```

Après une transition réelle, le sujet crée un événement immuable et notifie les observateurs :

```java
private void notifyStateChanged(NetworkStateType previous, NetworkStateType current) {
    if (observers.isEmpty()) {
        return;
    }
    NetworkEvent event = new NetworkEvent(previous, current, ++eventSequence);
    for (NetworkObserver observer : observers) {
        try {
            observer.onStateChanged(event);
        } catch (RuntimeException ignored) {
            // Un observateur defaillant ne doit pas compromettre la transition.
        }
    }
}
```

`NetworkEvent` est un `record` :

```java
public record NetworkEvent(NetworkStateType previous,
                           NetworkStateType current,
                           long sequence) {
    // validation : previous != current, sequence >= 1
}
```

Il ne contient **aucune référence** vers le réseau : un observateur ne peut pas déclencher de transition.

### 4.5 Exemple concret dans le projet

`Dashboard` enregistre les événements et produit un compte rendu :

```java
@Override
public synchronized void onStateChanged(NetworkEvent event) {
    events.add(Objects.requireNonNull(event, "event ne peut pas etre null"));
}
```

`Main` inscrit un `Dashboard` et affiche :

```text
#1 : CONSTRUCTION -> TRAINING
#2 : TRAINING -> TRAINED
```

`NetworkObserverTest` vérifie l'inscription idempotente, la désinscription, l'ordre des notifications, l'état déjà appliqué lors de la notification, l'isolation des exceptions et l'absence de notification lors d'un refus.

### 4.6 Avantages

- Découplage sujet/observateurs.
- Ajout d'un observateur sans modifier `NeuralNetwork`.
- Événement immuable et sans référence mutable au réseau.
- Liste `CopyOnWriteArrayList` adaptée aux notifications concurrentes.

### 4.7 Limites

- Notifications synchrones : un observateur lent ralentit la transition.
- Les exceptions `RuntimeException` des observateurs sont volontairement avalées ; elles ne sont pas journalisées par le sujet.
- Pas de bus d'événements, pas de persistance, pas de rejeu.
- Pas de garantie de livraison.

---

## 5. Decorator — enrichissement des couches

### 5.1 Problème à résoudre

Il faut ajouter des comportements à une couche (normalisation L2, monitoring) sans :

- modifier `InputLayer`, `HiddenLayer` ou `OutputLayer` ;
- créer une sous-classe par combinaison ;
- casser le câblage des neurones.

### 5.2 Pourquoi Decorator

Decorator permet d'empiler dynamiquement des comportements en respectant le contrat `Layer`. Chaque décorateur délègue au composant décoré et n'enrichit que le comportement souhaité.

### 5.3 Participants

| Rôle | Classe / interface |
|---|---|
| Component | `Layer` |
| ConcreteComponent | `InputLayer`, `HiddenLayer`, `OutputLayer` (via `AbstractLayer`) |
| Decorator | `LayerDecorator` |
| ConcreteDecorator | `NormalizationDecorator`, `MonitoringDecorator` |

### 5.4 Fonctionnement

`LayerDecorator` implémente `Layer` et délègue toutes les méthodes :

```java
public abstract class LayerDecorator implements Layer {

    private final Layer delegate;

    protected LayerDecorator(Layer delegate) {
        this.delegate = Objects.requireNonNull(delegate, "delegate ne peut pas etre null");
    }

    @Override
    public String name() { return delegate.name(); }

    @Override
    public int size() { return delegate.size(); }

    @Override
    public List<Neuron> neurons() { return delegate.neurons(); }

    @Override
    public double[] outputs() { return delegate.outputs(); }

    @Override
    public double[] forward() { return delegate.forward(); }
}
```

`NormalizationDecorator` applique une normalisation L2 et réécrit les valeurs dans les neurones :

```java
@Override
public double[] forward() {
    double[] raw = delegate().forward();

    double norm = 0.0;
    for (double value : raw) {
        if (!Double.isFinite(value)) {
            throw new IllegalStateException(...);
        }
        norm = Math.hypot(norm, value);
    }

    if (norm == 0.0) {
        return raw.clone();
    }

    double[] normalized = new double[raw.length];
    List<Neuron> neurons = delegate().neurons();
    for (int i = 0; i < raw.length; i++) {
        normalized[i] = raw[i] / norm;
        neurons.get(i).setOutput(normalized[i]);
    }
    return normalized;
}
```

`MonitoringDecorator` compte les appels et conserve une copie défensive :

```java
@Override
public double[] forward() {
    forwardCalls++;
    double[] result = delegate().forward();
    lastOutputs = result.clone();
    return result;
}
```

### 5.5 Exemple concret dans le projet

`DemoConfig` construit :

```java
HiddenLayer hidden = new HiddenLayer("hidden", 5, new SigmoidActivation());
MonitoringDecorator monitor =
        new MonitoringDecorator(new NormalizationDecorator(hidden));
```

L'ordre est significatif :

- `MonitoringDecorator(NormalizationDecorator(layer))` : le monitoring observe les sorties **normalisées** ;
- `NormalizationDecorator(MonitoringDecorator(layer))` : le monitoring observe les sorties **brutes**, puis la normalisation s'applique à l'extérieur.

`DecoratorIntegrationTest` vérifie que les décorateurs préservent les connexions, que la normalisation change la propagation aval, que les décorateurs empilés fonctionnent et que le monitoring compte un `forward()` par prédiction.

### 5.6 Avantages

- Ajout de comportements sans modifier les couches.
- Combinaison dynamique par empilement.
- Respect du contrat `Layer`.
- Les neurones sont partagés : le câblage reste intact.

### 5.7 Limites

- L'ordre d'empilement change le résultat observé.
- Les décorateurs ne sont pas thread-safe.
- La normalisation modifie la sémantique des sorties ; elle n'est pas neutre.
- Pas de décorateur de neurone, seulement de couche.
- Pas de cache ni de désactivation dynamique.

---

## 6. Logging Aspect — journalisation transversale

### 6.1 Problème à résoudre

La journalisation des appels métier est une préoccupation transversale. L'insérer directement dans `NeuralNetwork` mélangerait logique métier et logging, et dupliquerait le code.

### 6.2 Pourquoi AOP

Spring AOP permet d'intercepter des appels de méthodes et d'exécuter du code autour (`@Around`) sans modifier la classe cible. C'est adapté à la journalisation, à la mesure de durée et à la gestion d'erreurs transverses.

### 6.3 Participants

| Rôle | Classe |
|---|---|
| Aspect | `LoggingAspect` |
| Configuration | `AspectsConfig` (`@EnableAspectJAutoProxy`) |
| Cible | `NeuralNetwork.train`, `fit`, `predict` |
| Logger | `java.util.logging.Logger` |

### 6.4 Fonctionnement

`LoggingAspect` définit des pointcuts sur les méthodes métier :

```java
@Pointcut("execution(public * com.example.neuralnetwork.model.NeuralNetwork.train(..))")
public void trainOperation() {}

@Pointcut("execution(public * com.example.neuralnetwork.model.NeuralNetwork.fit(..))")
public void fitOperation() {}

@Pointcut("execution(public * com.example.neuralnetwork.model.NeuralNetwork.predict(..))")
public void predictOperation() {}

@Pointcut("trainOperation() || fitOperation() || predictOperation()")
public void businessOperations() {}
```

L'advice `@Around` mesure la durée et journalise :

```java
@Around("businessOperations()")
public Object logBusinessOperation(ProceedingJoinPoint joinPoint) throws Throwable {
    long start = System.nanoTime();
    try {
        Object result = joinPoint.proceed();
        long durationNanos = System.nanoTime() - start;
        log(Level.INFO, successMessage(joinPoint, durationNanos, result));
        return result;
    } catch (Throwable failure) {
        long durationNanos = System.nanoTime() - start;
        log(Level.WARNING, failureMessage(joinPoint, durationNanos, failure));
        throw failure;
    }
}
```

Le message contient :

- `SUCCESS` ou `FAILURE` ;
- `Classe#methode` ;
- les arguments formatés ;
- la durée en nanosecondes ;
- le résultat ou le type/message de l'exception.

Le logging est défensif : une erreur de logging est avalée pour ne jamais masquer le résultat ou l'exception métier.

### 6.5 Exemple concret dans le projet

`Main` configure JUL et affiche des lignes comme :

```text
[AOP] INFO SUCCESS NeuralNetwork#train args=[...] duration=1542600ns result=null
[AOP] WARNING FAILURE NeuralNetwork#train args=[...] duration=6054600ns
exception=...AuthenticationRequiredException: Acces refuse ...
```

`LoggingAspectTest` vérifie :

- le bean est un vrai proxy CGLIB ;
- l'interception de `train`, `fit`, `predict` ;
- la présence de la classe, de la méthode, des arguments, de la durée et du résultat ;
- la journalisation d'une exception et sa relance inchangée ;
- l'absence de journalisation des getters et méthodes internes ;
- qu'un appel direct sur la cible n'est pas intercepté.

### 6.6 Avantages

- Aucune pollution du code métier.
- Mesure de durée centralisée.
- Comportement préservé : résultat et exception inchangés.
- Activation/désactivation par configuration Spring.

### 6.7 Limites

- Spring AOP fonctionne par **proxies** : seuls les appels via le proxy sont interceptés.
- Les auto-invocations (`this.methode()`), les appels directs sur la cible, les méthodes `private`/`static`, les constructeurs et les éléments `final` échappent à l'aspect.
- `NeuralNetwork` doit rester non `final` et ses méthodes métier non `final` pour le proxy CGLIB.
- Le périmètre est limité à `NeuralNetwork.train/fit/predict`. Les couches et neurones ne sont pas des beans Spring : `Layer.forward()` et `Neuron.propagate()` ne sont pas journalisés.
- Pas de rotation de logs, pas de format structuré, pas d'intégration SLF4J.

---

## 7. Security Aspect — contrôle d'accès par rôles

### 7.1 Problème à résoudre

Certaines opérations métier (`train`, `fit`) doivent être réservées à des utilisateurs authentifiés possédant un rôle autorisé. Il faut éviter de mélanger cette vérification au code de calcul du réseau.

### 7.2 Pourquoi AOP + annotation

Une annotation `@Secured` déclare les rôles requis au plus près de la méthode. Un aspect `@Around` lit l'annotation et vérifie le contexte de sécurité avant `proceed()`. C'est explicite, localisé et facile à tester.

### 7.3 Participants

| Rôle | Classe / interface |
|---|---|
| Annotation | `@Secured` |
| Aspect | `SecurityAspect` |
| Contexte | `SecurityContext` |
| Stockage | `SecurityContextHolder` |
| Exceptions | `AuthenticationRequiredException`, `AccessDeniedException` |
| Cible | `NeuralNetwork.train`, `fit` |

### 7.4 Fonctionnement

L'annotation est runtime et ciblée sur les méthodes :

```java
@Documented
@Retention(RetentionPolicy.RUNTIME)
@Target(ElementType.METHOD)
public @interface Secured {
    String[] roles();
}
```

`NeuralNetwork` l'utilise sur les points d'entrée d'entraînement :

```java
@Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
public void train(double[][] inputs, double[][] targets) {
    runTraining("train", inputs, targets);
}

@Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
public void fit(double[][] inputs, double[][] targets) {
    runTraining("fit", inputs, targets);
}
```

`predict` reste volontairement non annoté.

L'aspect vérifie le contexte :

```java
@Around("@annotation(secured)")
public Object checkAccess(ProceedingJoinPoint joinPoint, Secured secured) throws Throwable {
    String[] allowedRoles = secured.roles();
    if (allowedRoles.length == 0) {
        throw new IllegalStateException(...);
    }

    SecurityContext context = SecurityContextHolder.getContext()
            .orElseThrow(() -> new AuthenticationRequiredException(...));

    if (!context.hasAnyRole(allowedRoles)) {
        throw new AccessDeniedException(...);
    }

    return joinPoint.proceed();
}
```

`SecurityContext` est immuable :

```java
public final class SecurityContext {
    private final String username;
    private final Set<String> roles;

    public boolean hasAnyRole(String... allowed) {
        for (String role : allowed) {
            if (hasRole(role)) {
                return true;
            }
        }
        return false;
    }
}
```

`SecurityContextHolder` utilise un `ThreadLocal` et propose des helpers avec `finally` :

```java
public static <T> T callAs(SecurityContext context, Supplier<T> action) {
    SecurityContext previous = CURRENT.get();
    try {
        setContext(context);
        return action.get();
    } finally {
        if (previous == null) {
            clear();
        } else {
            setContext(previous);
        }
    }
}
```

### 7.5 Exemple concret dans le projet

`Main` montre trois cas :

1. **sans authentification** → `AuthenticationRequiredException` ;
2. **avec le rôle `USER`** → `AccessDeniedException` ;
3. **avec `DATA_SCIENTIST`** via `callAs` → entraînement autorisé.

Après `callAs`, `SecurityContextHolder.isAuthenticated()` vaut `false` : le contexte a été nettoyé.

`SecurityAspectTest` vérifie :

- l'annotation runtime, la cible `METHOD`, les rôles déclarés ;
- le refus sans utilisateur ;
- le refus avec un rôle non autorisé ;
- l'accès avec `ADMIN`, `DATA_SCIENTIST` et plusieurs rôles ;
- l'accès à `predict` sans authentification ;
- l'interception réelle via le proxy CGLIB ;
- le contournement par appel direct sur l'objet brut (limite documentée) ;
- la coexistence avec `LoggingAspect` et l'ordre des aspects.

`SecurityContextHolderTest` vérifie le `ThreadLocal`, `clear`, `callAs`/`runAs`, la restauration du contexte précédent, le nettoyage malgré une exception et l'isolation entre threads.

### 7.6 Avantages

- Déclaration des rôles au plus près de la méthode.
- Vérification centralisée dans un aspect.
- Contexte immuable et nettoyage explicite.
- Exceptions métier explicites.
- Aucun couplage à Spring Security.

### 7.7 Limites

- **Sécurité pédagogique et simulée** : pas de mot de passe, pas de vérification d'identité, pas de stockage réel d'utilisateurs.
- `ThreadLocal` non propagé automatiquement entre threads ; nettoyage explicite requis.
- Seuls les appels via le proxy Spring sont contrôlés.
- Les auto-invocations, appels directs, méthodes `private`/`static`, constructeurs et éléments `final` contournent l'aspect.
- Les rôles sont des chaînes sensibles à la casse.
- `predict` n'est pas protégé.
- Ce mécanisme ne remplace pas Spring Security et ne doit pas être utilisé en production.

---

## 8. Principes SOLID

### 8.1 Single Responsibility Principle

Chaque classe a une responsabilité principale :

- `Connection` gère un lien et son poids ;
- `Neuron` calcule une sortie ;
- `AbstractLayer` gère une collection de neurones ;
- `NeuralNetwork` orchestre le réseau, les états et les observers ;
- `Dashboard` enregistre les événements ;
- `SecurityContextHolder` stocke le contexte courant ;
- `LoggingAspect` journalise ;
- `SecurityAspect` contrôle l'accès.

`NeuralNetwork` est volontairement un agrégat central : il concentre le câblage, les transitions et les notifications. Ce choix évite de disperser les règles de cohérence, au prix d'une classe plus riche.

### 8.2 Open/Closed Principle

- Strategy : ajout d'une activation sans modifier `Neuron`.
- Decorator : ajout d'un comportement de couche sans modifier les couches.
- State : ajout d'un état sans modifier les autres états.
- Observer : ajout d'un observateur sans modifier le sujet.
- Adapter : intégration d'une API legacy sans la modifier.

### 8.3 Liskov Substitution Principle

- `InputLayer`, `HiddenLayer`, `OutputLayer` sont utilisables partout où `Layer` est attendu.
- `LayerDecorator` respecte le contrat `Layer` et peut remplacer une couche.
- Les états concrets respectent `NetworkState`.

### 8.4 Interface Segregation Principle

Les interfaces sont courtes et ciblées :

- `ActivationFunction` : une seule méthode ;
- `NetworkObserver` : une seule méthode ;
- `Layer` : cinq méthodes ;
- `NetworkState` : cinq questions.

Aucune interface “fourre-tout” n'est imposée aux implémentations.

### 8.5 Dependency Inversion Principle

- `Neuron` dépend de `ActivationFunction`, pas d'une classe concrète.
- `NeuralNetwork` dépend de `Layer`, `NetworkState`, `NetworkObserver`.
- `AbstractLayer` dépend de `Neuron`, mais pas de `NeuralNetwork`.
- Les aspects dépendent de l'annotation et du contexte, pas du détail du calcul.

**Tradeoff assumé** : `NeuralNetwork` importe `@Secured` depuis `security`. Cela crée une dépendance du domaine vers une annotation d'infrastructure. Elle est justifiée par la lisibilité de l'examen (la sécurité est déclarée au plus près de la méthode). Une alternative serait un pointcut par nom de méthode dans `SecurityAspect`, au prix d'une sécurité moins explicite et plus fragile au renommage.

---

## 9. Choix architecturaux

### 9.1 Séparation domaine / infrastructure

Le domaine ne dépend pas de Spring. Spring n'apparaît que dans :

- `aop` (aspects) ;
- `config` (câblage) ;
- `Main` (contexte de démonstration).

Cela permet de tester le domaine sans conteneur et de comprendre les patterns indépendamment de Spring.

### 9.2 Transitions centralisées

Les transitions ne sont pas déclenchées par les états eux-mêmes. `NeuralNetwork.transitionTo(...)` valide la transition, applique le nouvel état, puis notifie les observers. Cette centralisation évite les incohérences et garantit que la notification correspond à un changement réel.

### 9.3 Événement immuable

`NetworkEvent` est un `record` sans référence au réseau. Les observateurs ne peuvent pas modifier l'état ni déclencher de transition. Cela réduit le couplage et les effets de bord.

### 9.4 Copies défensives

- `NeuralNetwork.layers()` renvoie une liste non modifiable.
- `NeuralNetwork.observers()` renvoie une copie.
- `Dashboard.history()` renvoie une copie.
- `MonitoringDecorator.lastOutputs()` renvoie une copie.
- `Connection` valide les poids à la construction et à chaque modification.

### 9.5 Décorateurs et câblage

Les décorateurs partagent les **mêmes neurones** que la couche décorée. Les connexions étant portées par les neurones, le câblage reste valide quel que soit l'empilement. C'est un choix essentiel pour que `Decorator` ne casse pas `NeuralNetwork`.

### 9.6 Aspects et proxies

`NeuralNetwork` est volontairement non `final`, et ses méthodes métier sont non `final`, pour permettre le proxy CGLIB. `AspectsConfig` active `@EnableAspectJAutoProxy`. `LoggingAspect` est `@Order(1)` et `SecurityAspect` est `@Order(2)` : le logging entoure la sécurité et journalise donc aussi les refus.

### 9.7 Configuration Spring découpée

- `AspectsConfig` : infrastructure AOP partagée ;
- `AopConfig` : petit réseau 2-2-1 pour les tests AOP ;
- `DemoConfig` : réseau 3-5-2, couche cachée décorée, pour `Main`.

Ce découpage évite de dupliquer les aspects et permet aux tests et à la démonstration d'utiliser la même infrastructure.

### 9.8 Hook d'entraînement

`doTraining` est un hook `protected` no-op. Ce choix permet de montrer le cycle `State` sans prétendre implémenter un algorithme d'apprentissage. Une sous-classe peut le surcharger pour un vrai entraînement, mais ce n'est pas fait dans ce projet.

### 9.9 SoftMax volontairement exclu

`ActivationFunction` est scalaire. SoftMax est une opération vectorielle qui normalise l'ensemble des sorties d'une couche ; l'ajouter au contrat par neurone serait incorrect. Le projet ne l'implémente donc pas.

---

## 10. Tests et validation

### 10.1 Résultat

```text
mvn clean test
Tests run: 191, Failures: 0, Errors: 0, Skipped: 0
BUILD SUCCESS
```

### 10.2 Répartition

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

### 10.3 Nature des tests

- Tests unitaires des stratégies, de l'adapter, des couches, des neurones, des connexions, des états, du contexte de sécurité.
- Tests d'intégration State + Observer, Decorator + propagation, Strategy + Adapter + Neuron.
- Tests Spring avec de vrais proxies CGLIB pour Logging et Security.
- Vérification de l'ordre des aspects et de la coexistence Logging + Security.
- Vérification du nettoyage du contexte de sécurité.

### 10.4 Ce que les tests ne prouvent pas

Les tests ne prouvent **pas** :

- un apprentissage réel ;
- une backpropagation ;
- une convergence ;
- une qualité de prédiction sur un jeu de données réel ;
- une sécurité de production.

`doTraining` reste un no-op, et les prédictions sont des propagations avant déterministes avec les poids initiaux.

---

## 11. Limites et évolutions possibles

### 11.1 Limites fonctionnelles

- Pas d'apprentissage réel : `doTraining` no-op.
- Pas de backpropagation ni de descente de gradient.
- Poids dans `[0, 1]` uniquement.
- Pas de SoftMax.
- Pas de persistance.
- Pas de ré-entraînement après `TRAINED`.
- Pas de gestion de datasets, de batchs, d'époques ou de métriques.

### 11.2 Limites AOP

- Proxies uniquement.
- Auto-invocations, appels directs, `private`/`static`, constructeurs et `final` non interceptés.
- Périmètre limité à `NeuralNetwork.train/fit/predict`.
- Pas de logging des couches/neurones.
- Pas de format structuré ni de rotation de logs.

### 11.3 Limites de sécurité

- Authentification simulée.
- `ThreadLocal` non propagé entre threads.
- Pas de Spring Security, pas de stockage d'utilisateurs, pas de chiffrement.
- Rôles sensibles à la casse.
- `predict` non protégé.
- Contournement possible par appel direct sur l'objet cible.

### 11.4 Évolutions possibles

- Implémenter une vraie backpropagation dans `doTraining`.
- Ajouter un état `FAILED` et une politique de reprise.
- Ajouter SoftMax via une abstraction de couche ou une stratégie vectorielle distincte.
- Ajouter un décorateur de neurone.
- Ajouter une persistance JSON des poids.
- Remplacer `ThreadLocal` par un contexte propagé explicitement ou par Spring Security.
- Ajouter des métriques et un format de logs structuré.
- Ajouter des tests de charge/concurrence.

---

## 12. Conclusion

Le projet illustre les sept patterns demandés dans un cadre cohérent :

- **Strategy** et **Adapter** pour les fonctions d'activation ;
- **State** pour le cycle de vie ;
- **Observer** pour les notifications ;
- **Decorator** pour les couches ;
- **Logging Aspect** et **Security Aspect** pour les préoccupations transverses.

Les patterns ne sont pas juxtaposés artificiellement : ils collaborent dans `Main` et dans les tests d'intégration. Les limites sont explicites, notamment l'absence d'apprentissage réel, la nature pédagogique de la sécurité et les contraintes des proxies Spring AOP.
