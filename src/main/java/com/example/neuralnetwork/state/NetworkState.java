package com.example.neuralnetwork.state;

/**
 * Pattern <b>State</b> : abstraction d'un etat du reseau.
 *
 * <p>Le comportement (autorisations + transitions) depend de l'etat concret.
 * <p><b>Les transitions sont centralisees dans le contexte</b>
 * {@code NeuralNetwork#transitionTo(NetworkStateType)} : un etat ne declenche
 * rien lui-meme, il <b>repond</b> aux questions (`canTrain`, `canFit`,
 * `canPredict`, `canTransitionTo`). Aucune transition incoherente n'est
 * possible via l'API publique.
 */
public interface NetworkState {

    /** @return type de cet etat */
    NetworkStateType type();

    /** @return true si {@code train()} est autorise dans cet etat */
    boolean canTrain();

    /** @return true si {@code fit()} est autorise dans cet etat */
    boolean canFit();

    /** @return true si {@code predict()} est autorise dans cet etat */
    boolean canPredict();

    /**
     * @param target etat cible
     * @return true si la transition {@code type() -> target} est autorisee
     */
    boolean canTransitionTo(NetworkStateType target);

    /** @return nom lisible de l'etat */
    default String name() {
        return type().name();
    }

    /** @return instance singleton correspondant au type */
    static NetworkState forType(NetworkStateType type) {
        return switch (type) {
            case CONSTRUCTION -> ConstructionState.INSTANCE;
            case TRAINING -> TrainingState.INSTANCE;
            case TRAINED -> TrainedState.INSTANCE;
        };
    }
}
