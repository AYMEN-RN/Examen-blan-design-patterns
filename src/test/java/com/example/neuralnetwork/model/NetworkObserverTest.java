package com.example.neuralnetwork.model;

import com.example.neuralnetwork.exception.InvalidInputException;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.observer.NetworkEvent;
import com.example.neuralnetwork.observer.NetworkObserver;
import com.example.neuralnetwork.state.NetworkStateType;
import org.junit.jupiter.api.Test;

import java.lang.reflect.Method;
import java.lang.reflect.RecordComponent;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Pattern Observer (Phase 5) : inscription/desinscription, reception et ordre
 * des notifications, plusieurs observateurs, absence de notification sur
 * operation invalide, isolation des erreurs d'un observateur, encapsulation.
 */
class NetworkObserverTest {

    private static NeuralNetwork net() {
        return new NeuralNetwork(List.of(new InputLayer("i", 1), new OutputLayer("o", 1)));
    }

    private static double[][] in() {
        return new double[][]{{1.0}};
    }

    private static double[][] out() {
        return new double[][]{{1.0}};
    }

    /** Observateur de test qui enregistre les evenements recus. */
    private static final class RecordingObserver implements NetworkObserver {
        private final List<NetworkEvent> events = new ArrayList<>();

        @Override
        public void onStateChanged(NetworkEvent event) {
            events.add(event);
        }
    }

    // ---------- inscription / desinscription ----------

    @Test
    void subscribeRegistersObserver() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();

        net.subscribe(observer);

        assertEquals(List.of(observer), net.observers());
    }

    @Test
    void subscribeIsIdempotent() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();

        net.subscribe(observer);
        net.subscribe(observer);

        assertEquals(1, net.observers().size(), "un observateur ne doit pas etre inscrit deux fois");
        net.train(in(), out());
        assertEquals(2, observer.events.size(), "deux transitions = deux notifications, pas quatre");
    }

    @Test
    void subscribeAndUnsubscribeRejectNull() {
        NeuralNetwork net = net();
        assertThrows(NullPointerException.class, () -> net.subscribe(null));
        assertThrows(NullPointerException.class, () -> net.unsubscribe(null));
    }

    @Test
    void unsubscribeRemovesObserverAndStopsNotifications() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();
        net.subscribe(observer);

        assertTrue(net.unsubscribe(observer));
        assertFalse(net.unsubscribe(observer), "seconde desinscription : rien a retirer");
        assertTrue(net.observers().isEmpty());

        net.train(in(), out());
        assertTrue(observer.events.isEmpty(), "un observateur desinscrit ne recoit rien");
    }

    @Test
    void observersListIsReadOnly() {
        NeuralNetwork net = net();
        assertThrows(UnsupportedOperationException.class,
                () -> net.observers().add(new RecordingObserver()));
    }

    // ---------- reception et ordre ----------

    @Test
    void receivesConstructionTrainingTrainedInOrder() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();
        net.subscribe(observer);

        net.train(in(), out());

        assertEquals(2, observer.events.size());
        NetworkEvent first = observer.events.get(0);
        NetworkEvent second = observer.events.get(1);

        assertEquals(NetworkStateType.CONSTRUCTION, first.previous());
        assertEquals(NetworkStateType.TRAINING, first.current());
        assertEquals(NetworkStateType.TRAINING, second.previous());
        assertEquals(NetworkStateType.TRAINED, second.current());

        assertEquals(1, first.sequence());
        assertEquals(2, second.sequence());
        assertEquals("CONSTRUCTION -> TRAINING", first.description());
        assertEquals("TRAINING -> TRAINED", second.description());
    }

    @Test
    void fitEmitsSameTransitionCycle() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();
        net.subscribe(observer);

        net.fit(in(), out());

        assertEquals(List.of(
                        NetworkStateType.CONSTRUCTION,
                        NetworkStateType.TRAINING,
                        NetworkStateType.TRAINED),
                List.of(observer.events.get(0).previous(),
                        observer.events.get(0).current(),
                        observer.events.get(1).current()));
    }

    @Test
    void networkAlreadyInNewStateWhenObserverIsNotified() {
        NeuralNetwork net = net();
        List<NetworkStateType> statesSeenByObserver = new ArrayList<>();
        net.subscribe(event -> statesSeenByObserver.add(net.stateType()));

        net.train(in(), out());

        assertEquals(List.of(NetworkStateType.TRAINING, NetworkStateType.TRAINED), statesSeenByObserver);
    }

    @Test
    void multipleObserversAllNotifiedInSubscriptionOrder() {
        NeuralNetwork net = net();
        List<String> order = new ArrayList<>();
        net.subscribe(event -> order.add("A" + event.sequence()));
        net.subscribe(event -> order.add("B" + event.sequence()));
        net.subscribe(event -> order.add("C" + event.sequence()));

        net.train(in(), out());

        assertEquals(List.of("A1", "B1", "C1", "A2", "B2", "C2"), order);
    }

    @Test
    void unsubscribingDuringNotificationDoesNotBreakOtherObservers() {
        NeuralNetwork net = net();
        RecordingObserver second = new RecordingObserver();
        NetworkObserver[] self = new NetworkObserver[1];
        self[0] = event -> net.unsubscribe(self[0]);

        net.subscribe(self[0]);
        net.subscribe(second);

        assertDoesNotThrow(() -> net.train(in(), out()));
        assertEquals(List.of(second), net.observers(), "l'observateur qui se retire pendant la notification est bien desinscrit");
        assertEquals(2, second.events.size(), "les autres observateurs recoivent toutes les transitions");
        assertEquals(NetworkStateType.TRAINED, net.stateType());
    }

    // ---------- absence de notification sur operation invalide ----------

    @Test
    void noNotificationWhenPredictRejectedInConstruction() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();
        net.subscribe(observer);

        assertThrows(InvalidNetworkStateException.class, () -> net.predict(new double[]{1.0}));

        assertTrue(observer.events.isEmpty());
        assertEquals(NetworkStateType.CONSTRUCTION, net.stateType());
    }

    @Test
    void noNotificationWhenSecondTrainingRejected() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();
        net.subscribe(observer);

        net.train(in(), out());
        assertEquals(2, observer.events.size());

        assertThrows(InvalidNetworkStateException.class, () -> net.train(in(), out()));
        assertThrows(InvalidNetworkStateException.class, () -> net.fit(in(), out()));

        assertEquals(2, observer.events.size(), "aucune notification pour une operation refusee");
        assertEquals(NetworkStateType.TRAINED, net.stateType());
    }

    @Test
    void noNotificationWhenTrainingDataInvalid() {
        NeuralNetwork net = net();
        RecordingObserver observer = new RecordingObserver();
        net.subscribe(observer);

        assertThrows(NullPointerException.class, () -> net.train(null, out()));
        assertThrows(NullPointerException.class, () -> net.train(in(), null));
        assertThrows(InvalidInputException.class, () -> net.train(new double[][]{}, new double[][]{}));
        assertThrows(InvalidInputException.class, () -> net.train(new double[][]{{1.0, 2.0}}, out()));

        assertTrue(observer.events.isEmpty(), "validation avant transition : aucune notification");
        assertEquals(NetworkStateType.CONSTRUCTION, net.stateType());
    }

    // ---------- isolation des erreurs d'un observateur ----------

    @Test
    void failingObserverDoesNotBreakTransitionNorOtherObservers() {
        NeuralNetwork net = net();
        RecordingObserver healthy = new RecordingObserver();
        NetworkObserver failing = event -> {
            throw new IllegalStateException("panne de l'observateur");
        };

        net.subscribe(failing);
        net.subscribe(healthy);

        assertDoesNotThrow(() -> net.train(in(), out()));

        assertEquals(NetworkStateType.TRAINED, net.stateType(), "la transition doit aboutir malgre l'exception");
        assertEquals(2, healthy.events.size(), "les autres observateurs sont notifies normalement");
        assertDoesNotThrow(() -> net.predict(new double[]{1.0}));
    }

    // ---------- encapsulation ----------

    @Test
    void notificationCarriesNoMutableNetworkReference() {
        Method[] methods = NetworkObserver.class.getDeclaredMethods();
        assertEquals(1, methods.length);
        assertEquals(1, methods[0].getParameterCount());
        assertEquals(NetworkEvent.class, methods[0].getParameterTypes()[0]);

        for (RecordComponent component : NetworkEvent.class.getRecordComponents()) {
            assertNotEquals(NeuralNetwork.class, component.getType(),
                    "l'evenement ne doit exposer aucune reference au reseau");
        }
    }

    @Test
    void eventRejectsNonChangeAndInvalidSequence() {
        assertThrows(IllegalArgumentException.class,
                () -> new NetworkEvent(NetworkStateType.TRAINING, NetworkStateType.TRAINING, 1));
        assertThrows(NullPointerException.class,
                () -> new NetworkEvent(null, NetworkStateType.TRAINING, 1));
        assertThrows(NullPointerException.class,
                () -> new NetworkEvent(NetworkStateType.CONSTRUCTION, null, 1));
        assertThrows(IllegalArgumentException.class,
                () -> new NetworkEvent(NetworkStateType.CONSTRUCTION, NetworkStateType.TRAINING, 0));
    }
}
