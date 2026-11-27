package com.example.neuralnetwork.state;

/**
 * Etat {@code Construction} (etat initial).
 *
 * <ul>
 *   <li>on assemble le reseau ;</li>
 *   <li>{@code train()} / {@code fit()} autorises ;</li>
 *   <li>{@code predict()} interdit ;</li>
 *   <li>seule transition sortante : {@code -> TRAINING}.</li>
 * </ul>
 */
public final class ConstructionState implements NetworkState {

    public static final ConstructionState INSTANCE = new ConstructionState();

    private ConstructionState() {
    }

    @Override
    public NetworkStateType type() {
        return NetworkStateType.CONSTRUCTION;
    }

    @Override
    public boolean canTrain() {
        return true;
    }

    @Override
    public boolean canFit() {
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
}
