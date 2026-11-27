# Diagrammes UML du projet

> **Navigation** : [README](../README.md) · [Rapport technique](rapport.md)

Ce document décrit les relations **réellement implémentées** dans le code Java. Les diagrammes sont écrits en Mermaid et peuvent être rendus par GitHub, GitLab, VS Code ou tout outil compatible Mermaid.

> **Lecture** : les diagrammes sont volontairement séparés par groupe de patterns pour rester lisibles. Le premier diagramme donne une vue d'ensemble ; les suivants détaillent chaque famille de classes.

## Légende

| Notation Mermaid | Signification |
|---|---|
| `A <|-- B` | B hérite de A |
| `A <|.. B` | B implémente l'interface A |
| `A *-- B` | composition (A possède B) |
| `A o-- B` | agrégation / référence |
| `A --> B` | association |
| `A ..> B` | dépendance / utilisation |
| `"1"`, `"*"` | cardinalités |

Les types de retour et les signatures complètes sont dans le code source ; les diagrammes privilégient la lisibilité.

---

## 1. Vue d'ensemble

```mermaid
classDiagram
    direction LR

    class NeuralNetwork
    class Layer
    class AbstractLayer
    class Neuron
    class Connection
    class ActivationFunction
    class NetworkState
    class NetworkObserver
    class NetworkEvent
    class LayerDecorator
    class LoggingAspect
    class SecurityAspect
    class Secured
    class SecurityContextHolder
    class SecurityContext
    class AspectsConfig

    NeuralNetwork *-- "2..*" Layer : layers
    NeuralNetwork --> "1" NetworkState : state
    NeuralNetwork o-- "*" NetworkObserver : observers
    NeuralNetwork ..> Secured : annote train/fit
    NeuralNetwork ..> Connection : cree et cable
    Layer <|.. AbstractLayer
    Layer <|.. LayerDecorator
    AbstractLayer *-- "1..*" Neuron : neurons
    Neuron --> "1" ActivationFunction : activation
    Neuron "1" --> "*" Connection : incoming
    Neuron "1" --> "*" Connection : outgoing
    Connection --> "1" Neuron : source
    Connection --> "1" Neuron : destination
    NetworkObserver ..> NetworkEvent : recoit
    LoggingAspect ..> NeuralNetwork : around train/fit/predict
    SecurityAspect ..> NeuralNetwork : around @Secured
    SecurityAspect ..> SecurityContextHolder : lit le contexte
    SecurityContextHolder --> SecurityContext : contient
    AspectsConfig --> LoggingAspect : cree
    AspectsConfig --> SecurityAspect : cree
```

---

## 2. Modèle du réseau

```mermaid
classDiagram
    class Layer {
        <<interface>>
        +name()
        +size()
        +neurons()
        +outputs()
        +forward()
    }

    class AbstractLayer {
        <<abstract>>
        -name : String
        -neurons : List~Neuron~
        +name()
        +size()
        +neurons()
        +outputs()
        +forward()
    }

    class InputLayer {
        +setInputs(inputs)
        +forward()
    }

    class HiddenLayer
    class OutputLayer

    class Neuron {
        -id : String
        -bias : double
        -activation : ActivationFunction
        -output : double
        -incoming : List~Connection~
        -outgoing : List~Connection~
        +weightedSum()
        +propagate()
        +setActivation(activation)
        +setBias(bias)
        +setOutput(output)
    }

    class Connection {
        -weight : double
        +source()
        +destination()
        +weight()
        +setWeight(weight)
    }

    class NeuralNetwork {
        -layers : List~Layer~
        -observers : CopyOnWriteArrayList~NetworkObserver~
        -state : NetworkState
        -eventSequence : long
        +fullyConnected(sizes)
        +train(inputs, targets)
        +fit(inputs, targets)
        +predict(input)
        +subscribe(observer)
        +unsubscribe(observer)
        +stateType()
        -transitionTo(target)
        -wireConsecutiveLayers()
    }

    Layer <|.. AbstractLayer
    AbstractLayer <|-- InputLayer
    AbstractLayer <|-- HiddenLayer
    AbstractLayer <|-- OutputLayer
    AbstractLayer *-- "1..*" Neuron : neurons
    Neuron --> "1" ActivationFunction : activation
    Neuron "1" --> "*" Connection : incoming
    Neuron "1" --> "*" Connection : outgoing
    Connection --> "1" Neuron : source
    Connection --> "1" Neuron : destination
    NeuralNetwork *-- "2..*" Layer : layers
    NeuralNetwork ..> Connection : cree dans wireConsecutiveLayers()
```

**Remarques fidèles au code** :

- `InputLayer.forward()` ne fait que recopier les entrées ; il n'y a ni biais ni activation sur la couche d'entrée.
- `HiddenLayer` et `OutputLayer` héritent du `forward()` de `AbstractLayer`, qui appelle `Neuron.propagate()` sur chaque neurone.
- Les connexions sont créées par `NeuralNetwork.wireConsecutiveLayers()` et s'enregistrent elles-mêmes dans les listes du neurone source et du neurone destination.
- Les poids sont validés dans `[0, 1]` par `Connection`.

---

## 3. Strategy + Adapter

```mermaid
classDiagram
    class ActivationFunction {
        <<interface>>
        +apply(x)
    }

    class IdentityActivation {
        +apply(x)
    }

    class SigmoidActivation {
        +apply(x)
    }

    class ReLUActivation {
        +apply(x)
    }

    class LegacyActivation {
        <<interface>>
        +activate(input)
    }

    class LegacyStepActivation {
        +activate(input)
    }

    class LegacyActivationAdapter {
        -legacy : LegacyActivation
        +apply(x)
        +legacy()
    }

    class Neuron {
        -activation : ActivationFunction
        +setActivation(activation)
        +propagate()
    }

    ActivationFunction <|.. IdentityActivation
    ActivationFunction <|.. SigmoidActivation
    ActivationFunction <|.. ReLUActivation
    ActivationFunction <|.. LegacyActivationAdapter
    LegacyActivation <|.. LegacyStepActivation
    LegacyActivationAdapter --> "1" LegacyActivation : adapte
    Neuron --> "1" ActivationFunction : strategie
```

**Remarques** :

- `ActivationFunction` est une interface fonctionnelle scalaire : `double apply(double)`.
- `LegacyActivation` est volontairement incompatible (`float activate(float)`), ce qui justifie l'Adapter.
- `LegacyActivationAdapter` est le seul pont entre les deux contrats ; `Neuron` ne connaît jamais `LegacyActivation`.
- SoftMax n'apparaît pas : ce n'est pas une stratégie scalaire par neurone.

---

## 4. State

```mermaid
classDiagram
    class NetworkState {
        <<interface>>
        +type()
        +canTrain()
        +canFit()
        +canPredict()
        +canTransitionTo(target)
        +name()
    }

    class ConstructionState {
        +type()
        +canTrain()
        +canFit()
        +canPredict()
        +canTransitionTo(target)
    }

    class TrainingState {
        +type()
        +canTrain()
        +canFit()
        +canPredict()
        +canTransitionTo(target)
    }

    class TrainedState {
        +type()
        +canTrain()
        +canFit()
        +canPredict()
        +canTransitionTo(target)
    }

    class NetworkStateType {
        <<enumeration>>
        CONSTRUCTION
        TRAINING
        TRAINED
    }

    class NeuralNetwork {
        -state : NetworkState
        +train(inputs, targets)
        +fit(inputs, targets)
        +predict(input)
        +stateType()
        -transitionTo(target)
    }

    NetworkState <|.. ConstructionState
    NetworkState <|.. TrainingState
    NetworkState <|.. TrainedState
    NetworkState ..> NetworkStateType : type()
    NeuralNetwork --> "1" NetworkState : etat courant
    NeuralNetwork ..> NetworkStateType : transitionTo()

    note for NeuralNetwork "Cycle reel : CONSTRUCTION -> TRAINING -> TRAINED. Les transitions sont centralisees dans NeuralNetwork.transitionTo()."
```

**Remarques** :

- Les trois états sont des singletons (`INSTANCE`) et ne déclenchent aucune transition eux-mêmes.
- `ConstructionState` autorise `train`/`fit` et la transition vers `TRAINING`.
- `TrainingState` n'autorise que la transition vers `TRAINED`.
- `TrainedState` autorise `predict` et aucune transition sortante.
- `NetworkState.forType(...)` est une fabrique statique utilitaire, non représentée comme relation UML.

---

## 5. Observer

```mermaid
classDiagram
    class NetworkObserver {
        <<interface>>
        +onStateChanged(event)
    }

    class Dashboard {
        -events : List~NetworkEvent~
        +onStateChanged(event)
        +history()
        +eventCount()
        +lastEvent()
        +report()
        +clear()
    }

    class NetworkEvent {
        <<record>>
        +previous : NetworkStateType
        +current : NetworkStateType
        +sequence : long
        +description()
    }

    class NeuralNetwork {
        -observers : CopyOnWriteArrayList~NetworkObserver~
        -eventSequence : long
        +subscribe(observer)
        +unsubscribe(observer)
        +observers()
        -notifyStateChanged(previous, current)
    }

    NetworkObserver <|.. Dashboard
    NeuralNetwork o-- "*" NetworkObserver : observers
    NetworkObserver ..> NetworkEvent : recoit
    NetworkEvent --> "1" NetworkStateType : previous
    NetworkEvent --> "1" NetworkStateType : current
```

**Remarques** :

- `NetworkEvent` est un `record` immuable et ne contient **aucune référence** vers `NeuralNetwork`.
- `NeuralNetwork` utilise une `CopyOnWriteArrayList`, ce qui rend l'itération stable pendant les notifications.
- Les `RuntimeException` d'un observateur sont isolées ; la transition et les autres observateurs continuent.
- `Dashboard` est un observateur concret qui enregistre les événements sans effet de bord sur la sortie standard.

---

## 6. Decorator

```mermaid
classDiagram
    class Layer {
        <<interface>>
        +name()
        +size()
        +neurons()
        +outputs()
        +forward()
    }

    class AbstractLayer {
        <<abstract>>
    }

    class InputLayer
    class HiddenLayer
    class OutputLayer

    class LayerDecorator {
        <<abstract>>
        -delegate : Layer
        +delegate()
        +name()
        +size()
        +neurons()
        +outputs()
        +forward()
    }

    class NormalizationDecorator {
        +forward()
    }

    class MonitoringDecorator {
        -forwardCalls : long
        -lastOutputs : double[]
        +forward()
        +forwardCalls()
        +lastOutputs()
        +reset()
    }

    class NeuralNetwork {
        -layers : List~Layer~
        +predict(input)
    }

    Layer <|.. AbstractLayer
    Layer <|.. LayerDecorator
    AbstractLayer <|-- InputLayer
    AbstractLayer <|-- HiddenLayer
    AbstractLayer <|-- OutputLayer
    LayerDecorator <|-- NormalizationDecorator
    LayerDecorator <|-- MonitoringDecorator
    LayerDecorator o-- "1" Layer : delegate
    AbstractLayer *-- "1..*" Neuron : neurons
    NeuralNetwork *-- "2..*" Layer : layers
```

**Remarques** :

- `LayerDecorator` implémente `Layer` et délègue **toutes** les méthodes à `delegate`.
- `NormalizationDecorator` et `MonitoringDecorator` ne surchargent que `forward()`.
- `neurons()` renvoie les **mêmes neurones** que la couche décorée : le câblage reste intact.
- L'ordre d'empilement est significatif :
  - `MonitoringDecorator(NormalizationDecorator(layer))` observe les sorties normalisées ;
  - `NormalizationDecorator(MonitoringDecorator(layer))` observe les sorties brutes.
- `DemoConfig` utilise le premier ordre.

---

## 7. Aspects AOP, sécurité et configuration Spring

```mermaid
classDiagram
    class NeuralNetwork {
        +train(inputs, targets)
        +fit(inputs, targets)
        +predict(input)
    }

    class LoggingAspect {
        <<aspect>>
        +logBusinessOperation(joinPoint)
    }

    class SecurityAspect {
        <<aspect>>
        +checkAccess(joinPoint, secured)
    }

    class Secured {
        <<annotation>>
        +roles()
    }

    class SecurityContext {
        -username : String
        -roles : Set~String~
        +username()
        +roles()
        +hasRole(role)
        +hasAnyRole(allowed)
    }

    class SecurityContextHolder {
        -CURRENT : ThreadLocal~SecurityContext~
        +setContext(context)
        +getContext()
        +isAuthenticated()
        +clear()
        +runAs(context, action)
        +callAs(context, action)
    }

    class NeuralNetworkException
    class AuthenticationRequiredException
    class AccessDeniedException

    class AspectsConfig {
        <<configuration>>
        +loggingAspect()
        +securityAspect()
    }

    class AopConfig {
        <<configuration>>
        +neuralNetwork()
    }

    class DemoConfig {
        <<configuration>>
        +hiddenLayerMonitor()
        +neuralNetwork(monitor)
    }

    class Main

    LoggingAspect ..> NeuralNetwork : around train/fit/predict
    SecurityAspect ..> NeuralNetwork : around @Secured
    SecurityAspect ..> Secured : lit roles()
    SecurityAspect ..> SecurityContextHolder : getContext()
    SecurityAspect ..> AuthenticationRequiredException : leve
    SecurityAspect ..> AccessDeniedException : leve
    SecurityContextHolder --> SecurityContext : contient
    AuthenticationRequiredException --|> NeuralNetworkException
    AccessDeniedException --|> NeuralNetworkException
    AspectsConfig --> LoggingAspect : cree
    AspectsConfig --> SecurityAspect : cree
    AopConfig ..> AspectsConfig : importe
    DemoConfig ..> AspectsConfig : importe
    DemoConfig ..> NeuralNetwork : cree
    DemoConfig ..> MonitoringDecorator : cree
    DemoConfig ..> NormalizationDecorator : cree
    DemoConfig ..> HiddenLayer : cree
    Main ..> DemoConfig : contexte Spring
    Main ..> SecurityContextHolder : callAs/runAs
    Main ..> NeuralNetwork : appels via proxy
```

**Remarques** :

- `LoggingAspect` est `@Order(1)` et `SecurityAspect` est `@Order(2)` : le logging entoure la sécurité.
- `SecurityAspect` intercepte les méthodes annotées `@Secured` via `@annotation(secured)`.
- `train` et `fit` portent `@Secured(roles = {"ADMIN", "DATA_SCIENTIST"})` ; `predict` n'est pas annoté.
- `AopConfig` et `DemoConfig` importent `AspectsConfig`, qui active `@EnableAspectJAutoProxy` et déclare les deux aspects.
- `Main` obtient `NeuralNetwork` depuis le contexte Spring : les appels passent réellement par le proxy CGLIB.
- `SecurityContextHolder` utilise un `ThreadLocal` et expose `clear()` ainsi que les helpers `callAs`/`runAs` avec `finally`.

---

## 8. Relations entre les patterns

| Relation | Explication |
|---|---|
| State + Observer | Chaque transition réelle déclenche un `NetworkEvent` vers les observateurs |
| Decorator + Layer | Les décorateurs respectent le contrat `Layer` et partagent les neurones |
| Strategy + Adapter | L'Adapter rend une ancienne stratégie compatible avec `ActivationFunction` |
| Strategy + Neuron | Chaque neurone peut recevoir une stratégie différente |
| Logging + Security | Le logging entoure la sécurité et journalise aussi les refus |
| Security + State | Un refus de sécurité intervient **avant** l'exécution métier ; l'état reste inchangé |
| Spring + AOP | `AspectsConfig` active les proxies ; `AopConfig`/`DemoConfig` fournissent les beans |

---

## 9. Éléments volontairement omis

Pour rester lisible, les diagrammes ne détaillent pas :

- les getters/setters triviaux ;
- les constructeurs ;
- les classes de tests ;
- les détails de la hiérarchie d'exceptions au-delà de `NeuralNetworkException` ;
- les méthodes privées de validation (`validateTrainingData`, `checkSample`) ;
- les détails de `Main` (configuration JUL, affichage).

Ces éléments sont documentés dans le [rapport technique](rapport.md) et dans le code source.
