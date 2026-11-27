package com.example.neuralnetwork.state;

/**
 * Etat {@code Training} (transitoire, entrainement en cours).
 *
 * <ul>
 *   <li>{@code train()} / {@code fit()} interdits (deja en cours) ;</li>
 *   <li>{@code predict()} interdit ;</li>
 *   <li>seule transition sortante : {@code -> TRAINED}. Cet etat est atteint
 *       en interne par {@code NeuralNetwork} puis quitte immediatement ;</li>
 *   <li>le hook {@code doTraining} s'execute pendant cet etat.</li>
 * </ul>
 */
public final class TrainingState implements NetworkState {

    public static final TrainingState INSTANCE = new TrainingState();

    private TrainingState() {
    }

    @Override
    public NetworkStateType type() {
        return NetworkStateType.TRAINING;
    }

    @Override
    public boolean canTrain() {
        return false;
    }

    @Override
    public boolean canFit() {
        return false;
    }

    @Override
    public boolean canPredict() {
        return false;
    }

    @Override
    public boolean canTransitionTo(NetworkStateType target) {
        return target == NetworkStateType.TRAINED;
    }
}
