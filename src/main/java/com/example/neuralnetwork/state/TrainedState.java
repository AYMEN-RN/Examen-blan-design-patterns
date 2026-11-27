package com.example.neuralnetwork.state;

/**
 * Etat {@code Trained} (entrainement termine).
 *
 * <ul>
 *   <li>{@code predict()} autorise ;</li>
 *   <li>{@code train()} / {@code fit()} interdits (pas de re-entrainement
 *       silencieux, pas de transition incoherente) ;</li>
 *   <li>aucune transition sortante.</li>
 * </ul>
 */
public final class TrainedState implements NetworkState {

    public static final TrainedState INSTANCE = new TrainedState();

    private TrainedState() {
    }

    @Override
    public NetworkStateType type() {
        return NetworkStateType.TRAINED;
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
        return true;
    }

    @Override
    public boolean canTransitionTo(NetworkStateType target) {
        return false;
    }
}
