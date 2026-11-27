package com.example.neuralnetwork.model;

import com.example.neuralnetwork.exception.InvalidInputException;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.state.ConstructionState;
import com.example.neuralnetwork.state.NetworkState;
import com.example.neuralnetwork.state.NetworkStateType;
import com.example.neuralnetwork.state.TrainedState;
import com.example.neuralnetwork.state.TrainingState;
import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pattern State (Phase 4). Etat initial, transitions valides/interdites,
 * cycle Construction -> Training -> Trained, restrictions de predict(),
 * exceptions explicites, transitions centralisees.
 */
class NeuralNetworkStateTest {

    private static NeuralNetwork net11() {
        return new NeuralNetwork(List.of(new InputLayer("i", 1), new OutputLayer("o", 1)));
    }

    private static double[][] in1() { return new double[][]{{1.0}}; }
    private static double[][] out1() { return new double[][]{{1.0}}; }

    // ---------- etat initial ----------
    @Test
    void initialStateIsConstruction() {
        NeuralNetwork net = net11();
        assertEquals(NetworkStateType.CONSTRUCTION, net.stateType());
        assertInstanceOf(ConstructionState.class, net.state());
    }

    // ---------- train : Construction -> Training -> Trained ----------
    @Test
    void trainGoesConstructionTrainingTrained() {
        ProbeNetwork net = new ProbeNetwork();
        assertEquals(NetworkStateType.CONSTRUCTION, net.stateType());

        net.train(in1(), out1());

        // pendant doTraining, on est en TRAINING ; a l'arrivee, TRAINED
        assertEquals(NetworkStateType.TRAINING, net.duringTraining);
        assertEquals(NetworkStateType.TRAINED, net.stateType());
        assertInstanceOf(TrainedState.class, net.state());
    }

    // ---------- fit : meme cycle, sans contournement ----------
    @Test
    void fitGoesConstructionTrainingTrained() {
        ProbeNetwork net = new ProbeNetwork();
        net.fit(in1(), out1());

        assertEquals(NetworkStateType.TRAINING, net.duringTraining);
        assertEquals(NetworkStateType.TRAINED, net.stateType());
    }

    @Test
    void noShortcutConstructionDirectlyToTrained() {
        // transitions autorisees verifiees sur les etats ; pas de Construction->Trained
        assertFalse(ConstructionState.INSTANCE.canTransitionTo(NetworkStateType.TRAINED));
        assertTrue(ConstructionState.INSTANCE.canTransitionTo(NetworkStateType.TRAINING));
        assertTrue(TrainingState.INSTANCE.canTransitionTo(NetworkStateType.TRAINED));
        assertFalse(TrainingState.INSTANCE.canTransitionTo(NetworkStateType.CONSTRUCTION));
        assertFalse(TrainingState.INSTANCE.canTransitionTo(NetworkStateType.TRAINING));
        assertFalse(TrainedState.INSTANCE.canTransitionTo(NetworkStateType.TRAINING));
        assertFalse(TrainedState.INSTANCE.canTransitionTo(NetworkStateType.TRAINED));
        assertFalse(TrainedState.INSTANCE.canTransitionTo(NetworkStateType.CONSTRUCTION));
    }

    @Test
    void trainingHookExecutesInTrainingState() {
        ProbeNetwork net = new ProbeNetwork();
        net.train(in1(), out1());
        assertEquals(NetworkStateType.TRAINING, net.duringTraining);
    }

    // ---------- restrictions par etat ----------
    @Test
    void trainAndFitForbiddenOutsideConstruction() {
        // Training : interdits (verifie via probe en cours d'entrainement)
        ProbeNetwork probe = new ProbeNetwork();
        probe.train(in1(), out1());
        assertTrue(probe.trainThrewInTraining, "train() en Training doit etre interdit");

        // Trained : interdits
        NeuralNetwork trained = net11();
        trained.train(in1(), out1());
        assertThrows(InvalidNetworkStateException.class, () -> trained.train(in1(), out1()));
        assertThrows(InvalidNetworkStateException.class, () -> trained.fit(in1(), out1()));
    }

    @Test
    void perStateCapabilities() {
        // Construction
        assertTrue(ConstructionState.INSTANCE.canTrain());
        assertTrue(ConstructionState.INSTANCE.canFit());
        assertFalse(ConstructionState.INSTANCE.canPredict());
        // Training
        assertFalse(TrainingState.INSTANCE.canTrain());
        assertFalse(TrainingState.INSTANCE.canFit());
        assertFalse(TrainingState.INSTANCE.canPredict());
        // Trained
        assertFalse(TrainedState.INSTANCE.canTrain());
        assertFalse(TrainedState.INSTANCE.canFit());
        assertTrue(TrainedState.INSTANCE.canPredict());
    }

    // ---------- predict ----------
    @Test
    void predictForbiddenInConstruction() {
        NeuralNetwork net = net11();
        InvalidNetworkStateException ex = assertThrows(InvalidNetworkStateException.class,
                () -> net.predict(new double[]{1.0}));
        assertTrue(ex.getMessage().contains("TRAINED") || ex.getMessage().contains("Trained"),
                "message explicite attendu : " + ex.getMessage());
        assertEquals(NetworkStateType.CONSTRUCTION, net.stateType());
    }

    @Test
    void predictForbiddenInTraining() {
        ProbeNetwork net = new ProbeNetwork();
        net.train(in1(), out1());
        assertTrue(net.predictThrewInTraining, "predict() en Training doit etre interdit");
        // apres l'entrainement, on est Trained
        assertEquals(NetworkStateType.TRAINED, net.stateType());
    }

    @Test
    void predictAllowedOnlyWhenTrained() {
        NeuralNetwork net = net11();
        assertThrows(InvalidNetworkStateException.class, () -> net.predict(new double[]{1.0}));

        net.train(in1(), out1());
        assertDoesNotThrow(() -> net.predict(new double[]{1.0}));
        assertEquals(NetworkStateType.TRAINED, net.stateType());
    }

    @Test
    void predictViaFitWhenTrained() {
        NeuralNetwork net = net11();
        net.fit(in1(), out1());
        assertDoesNotThrow(() -> net.predict(new double[]{1.0}));
    }

    // ---------- validation des donnees : etat inchange ----------
    @Test
    void invalidTrainingDataRejectedWithoutStateChange() {
        NeuralNetwork net = net11();

        assertThrows(NullPointerException.class, () -> net.train(null, out1()));
        assertThrows(NullPointerException.class, () -> net.train(in1(), null));
        assertThrows(InvalidInputException.class, () -> net.train(new double[][]{}, new double[][]{}));
        assertThrows(InvalidInputException.class, () -> net.train(in1(), new double[][]{new double[1], new double[1]}));
        assertThrows(InvalidInputException.class, () -> net.train(new double[][]{new double[2]}, out1())); // mauvaise taille entree
        assertThrows(InvalidInputException.class, () -> net.train(in1(), new double[][]{new double[2]}));   // mauvaise taille cible
        assertThrows(InvalidInputException.class, () -> net.train(new double[][]{{Double.NaN}}, out1()));
        assertThrows(InvalidInputException.class, () -> net.train(in1(), new double[][]{{Double.POSITIVE_INFINITY}}));

        // etat toujours Construction apres echecs
        assertEquals(NetworkStateType.CONSTRUCTION, net.stateType());
        // puis un entrainement valide fonctionne
        assertDoesNotThrow(() -> net.train(in1(), out1()));
        assertEquals(NetworkStateType.TRAINED, net.stateType());
    }

    // ---------- doTraining no-op : simulation, pas d'apprentissage ----------
    @Test
    void defaultDoTrainingIsNoOpSimulation() {
        NeuralNetwork net = net11();
        double weightBefore = net.outputLayer().neurons().get(0).incomingConnections().get(0).weight();
        double biasBefore = net.outputLayer().neurons().get(0).bias();

        net.train(in1(), out1());

        double weightAfter = net.outputLayer().neurons().get(0).incomingConnections().get(0).weight();
        double biasAfter = net.outputLayer().neurons().get(0).bias();
        assertEquals(weightBefore, weightAfter, 1e-12, "no-op : poids inchange");
        assertEquals(biasBefore, biasAfter, 1e-12, "no-op : biais inchange");
    }

    // ---------- transitions incoherentes impossibles ----------
    @Test
    void noInconsistentTransitionsFromAnyState() {
        // Construction ne va pas vers Trained ni Construction ; Training seulement vers Trained ; Trained terminal
        for (NetworkState s : List.of(ConstructionState.INSTANCE, TrainingState.INSTANCE, TrainedState.INSTANCE)) {
            for (NetworkStateType target : NetworkStateType.values()) {
                boolean allowed = s.canTransitionTo(target);
                boolean expected = switch (s.type()) {
                    case CONSTRUCTION -> target == NetworkStateType.TRAINING;
                    case TRAINING -> target == NetworkStateType.TRAINED;
                    case TRAINED -> false;
                };
                assertEquals(expected, allowed, s.type() + " -> " + target);
            }
        }
    }

    // ---------- NetworkState.forType ----------
    @Test
    void forTypeReturnsSingletons() {
        assertSame(ConstructionState.INSTANCE, NetworkState.forType(NetworkStateType.CONSTRUCTION));
        assertSame(TrainingState.INSTANCE, NetworkState.forType(NetworkStateType.TRAINING));
        assertSame(TrainedState.INSTANCE, NetworkState.forType(NetworkStateType.TRAINED));
    }

    // ---------- exception explicite ----------
    @Test
    void invalidStateExceptionIsExplicit() {
        NeuralNetwork net = net11();
        InvalidNetworkStateException ex = assertThrows(InvalidNetworkStateException.class,
                () -> net.predict(new double[]{1.0}));
        assertNotNull(ex.getMessage());
        assertFalse(ex.getMessage().isBlank());
    }

    /** Reseau sonde pour observer l'etat transitoire TRAINING et les reentrances. */
    static final class ProbeNetwork extends NeuralNetwork {
        NetworkStateType duringTraining;
        boolean trainThrewInTraining;
        boolean predictThrewInTraining;

        ProbeNetwork() {
            super(List.of(new InputLayer("i", 1), new OutputLayer("o", 1)));
        }

        @Override
        protected void doTraining(double[][] inputs, double[][] targets) {
            this.duringTraining = stateType();
            try {
                train(inputs, targets);
                this.trainThrewInTraining = false;
            } catch (InvalidNetworkStateException e) {
                this.trainThrewInTraining = true;
            }
            try {
                predict(new double[]{0.0});
                this.predictThrewInTraining = false;
            } catch (InvalidNetworkStateException e) {
                this.predictThrewInTraining = true;
            }
        }
    }
}
