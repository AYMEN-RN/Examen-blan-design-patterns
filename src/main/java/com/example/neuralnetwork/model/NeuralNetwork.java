package com.example.neuralnetwork.model;

import com.example.neuralnetwork.connection.Connection;
import com.example.neuralnetwork.exception.InvalidInputException;
import com.example.neuralnetwork.exception.InvalidNetworkStateException;
import com.example.neuralnetwork.layer.HiddenLayer;
import com.example.neuralnetwork.layer.InputLayer;
import com.example.neuralnetwork.layer.Layer;
import com.example.neuralnetwork.layer.LayerDecorator;
import com.example.neuralnetwork.layer.OutputLayer;
import com.example.neuralnetwork.neuron.Neuron;
import com.example.neuralnetwork.observer.NetworkEvent;
import com.example.neuralnetwork.observer.NetworkObserver;
import com.example.neuralnetwork.security.Secured;
import com.example.neuralnetwork.state.NetworkState;
import com.example.neuralnetwork.state.NetworkStateType;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Reseau de neurones : suite ordonnee de {@link Layer}s.
 *
 * <p>Architecture entierement connectee entre couches consecutives : chaque
 * neurone d'une couche est relie par une {@link Connection} (poids dans
 * [0,1]) a chaque neurone de la couche suivante.
 *
 * <p><b>Pattern State (Phase 4) :</b> {@link NetworkState} + 3 etats concrets.
 * <ul>
 *   <li>etat initial {@link NetworkStateType#CONSTRUCTION} ;</li>
 *   <li>{@code train(...)} / {@code fit(...)} : {@code Construction -> Training
 *       -> Trained}, <b>sans raccourci</b>, hook {@code doTraining} execute en
 *       etat {@code Training} ;</li>
 *   <li>{@code predict(...)} autorise <b>uniquement</b> en {@code Trained} ;</li>
 *   <li>operations interdites -> {@link InvalidNetworkStateException} ;</li>
 *   <li><b>transitions centralisees ici</b> dans {@link #transitionTo} et
 *       validees, non dispersees dans les classes d'etat.</li>
 * </ul>
 *
 * <p><b>Pattern Observer (Phase 5) :</b> le reseau est le <i>sujet</i>. Les
 * {@link NetworkObserver} s'inscrivent/se desinscrivent, et sont notifies
 * <b>uniquement lors d'un changement d'etat reel</b>
 * ({@code CONSTRUCTION -> TRAINING} puis {@code TRAINING -> TRAINED}), avec un
 * {@link NetworkEvent} immuable. Les exceptions d'un observateur sont isolees :
 * elles ne bloquent ni la transition ni les autres observateurs.
 *
 * <p><b>Pattern Decorator (Phase 6) :</b> une couche peut etre decoree
 * ({@link LayerDecorator}, {@link com.example.neuralnetwork.layer.NormalizationDecorator},
 * {@link com.example.neuralnetwork.layer.MonitoringDecorator}) sans modifier
 * les classes de couche. Les controles de type du constructeur et les
 * accesseurs typés ({@link #inputLayer()}, {@link #outputLayer()}) remontent la
 * chaine de decorateurs jusqu'au composant reel ; le cablage et la propagation
 * utilisent les neurones delegues, donc les connexions restent intactes.
 *
 * <p><b>Securite (Phase 8) :</b> {@link #train} et {@link #fit} sont annotes
 * {@link Secured} ({@code ADMIN} ou {@code DATA_SCIENTIST}). La verification
 * n'a lieu qu'a travers un proxy Spring ({@code SecurityAspect}) ; un appel
 * direct sur l'objet n'est pas securise. {@link #predict} reste volontairement
 * non annote (inference ouverte).
 *
 * <p><b>Phase 1/2 inchangees :</b> structure + propagation avant + Strategy +
 * Adapter conserves. Classe <b>non {@code final}</b> (proxifiable AOP,
 * Phase 7/8). NB AOP : les transitions internes s'executent sur {@code this},
 * non re-advisables.
 */
public class NeuralNetwork {

    private final List<Layer> layers;
    private final CopyOnWriteArrayList<NetworkObserver> observers = new CopyOnWriteArrayList<>();
    private NetworkState state;
    private long eventSequence;

    /**
     * Construit un reseau a partir de couches deja creees, puis cable une
     * architecture entierement connectee entre couches consecutives.
     *
     * @param layers couches ordonnees : premiere = entree, derniere = sortie
     */
    public NeuralNetwork(List<Layer> layers) {
        Objects.requireNonNull(layers, "layers ne peut pas etre null");
        if (layers.size() < 2) {
            throw new IllegalArgumentException("Un reseau requiert au moins une couche d'entree et une de sortie");
        }
        if (!(unwrapLayer(layers.get(0)) instanceof InputLayer)) {
            throw new IllegalArgumentException("La premiere couche doit etre une InputLayer (ou la decorer)");
        }
        if (!(unwrapLayer(layers.get(layers.size() - 1)) instanceof OutputLayer)) {
            throw new IllegalArgumentException("La derniere couche doit etre une OutputLayer (ou la decorer)");
        }
        for (int i = 1; i < layers.size() - 1; i++) {
            if (!(unwrapLayer(layers.get(i)) instanceof HiddenLayer)) {
                throw new IllegalArgumentException("Les couches intermediaires doivent etre des HiddenLayer (ou les decorer)");
            }
        }
        List<Layer> copy = new ArrayList<>(layers);
        for (Layer layer : copy) {
            Objects.requireNonNull(layer, "aucune couche ne peut etre null");
        }
        this.layers = Collections.unmodifiableList(copy);
        this.state = NetworkState.forType(NetworkStateType.CONSTRUCTION);
        wireConsecutiveLayers();
    }

    /**
     * Fabrique un reseau entierement connecte.
     *
     * @param sizes tailles des couches ; ex. {@code fullyConnected(3, 5, 2)}
     * @return reseau cable, poids initiaux {@link Connection#DEFAULT_WEIGHT}, biais 0, etat Construction
     */
    public static NeuralNetwork fullyConnected(int... sizes) {
        Objects.requireNonNull(sizes, "sizes ne peut pas etre null");
        if (sizes.length < 2) {
            throw new IllegalArgumentException("Fournir au moins 2 tailles (entree, sortie)");
        }
        List<Layer> built = new ArrayList<>(sizes.length);
        built.add(new InputLayer("input", requirePositive(sizes[0], 0)));
        for (int i = 1; i < sizes.length - 1; i++) {
            built.add(new HiddenLayer("hidden-" + i, requirePositive(sizes[i], i)));
        }
        built.add(new OutputLayer("output", requirePositive(sizes[sizes.length - 1], sizes.length - 1)));
        return new NeuralNetwork(built);
    }

    private static int requirePositive(int value, int index) {
        if (value < 1) {
            throw new IllegalArgumentException("Taille de couche >= 1 requise (index " + index + ") : " + value);
        }
        return value;
    }

    /** Cable chaque neurone vers tous les neurones de la couche suivante. */
    private void wireConsecutiveLayers() {
        for (int i = 0; i < layers.size() - 1; i++) {
            Layer previous = layers.get(i);
            Layer current = layers.get(i + 1);
            for (Neuron source : previous.neurons()) {
                for (Neuron destination : current.neurons()) {
                    new Connection(source, destination, Connection.DEFAULT_WEIGHT);
                }
            }
        }
    }

    /** @return couches ordonnees (lecture seule) */
    public List<Layer> layers() {
        return layers;
    }

    /** @return couche d'entree (composant reel, decorateurs eventuellement traverses) */
    public InputLayer inputLayer() {
        return (InputLayer) unwrapLayer(layers.get(0));
    }

    /** @return couche de sortie (composant reel, decorateurs eventuellement traverses) */
    public OutputLayer outputLayer() {
        return (OutputLayer) unwrapLayer(layers.get(layers.size() - 1));
    }

    /**
     * Remonte la chaine de {@link LayerDecorator} jusqu'au composant reel.
     *
     * @param layer couche eventuellement decoree
     * @return couche non decoree
     */
    private static Layer unwrapLayer(Layer layer) {
        Layer current = layer;
        while (current instanceof LayerDecorator decorator) {
            current = decorator.delegate();
        }
        return current;
    }

    // ---------------- Pattern State ----------------

    /** @return type de l'etat courant */
    public NetworkStateType stateType() {
        return state.type();
    }

    /** @return etat courant */
    public NetworkState state() {
        return state;
    }

    // ---------------- Pattern Observer ----------------

    /**
     * Inscrit un observateur. Inscription <b>idempotente</b> : un observateur
     * deja inscrit n'est pas ajoute une seconde fois (donc notifie une seule
     * fois par transition).
     *
     * @param observer observateur a inscrire
     * @throws NullPointerException si {@code observer} est null
     */
    public void subscribe(NetworkObserver observer) {
        Objects.requireNonNull(observer, "observer ne peut pas etre null");
        observers.addIfAbsent(observer);
    }

    /**
     * Desinscrit un observateur ; il ne recevra plus aucune notification.
     *
     * @param observer observateur a retirer
     * @return true s'il etait inscrit et a ete retire, false sinon
     * @throws NullPointerException si {@code observer} est null
     */
    public boolean unsubscribe(NetworkObserver observer) {
        Objects.requireNonNull(observer, "observer ne peut pas etre null");
        return observers.remove(observer);
    }

    /** @return observateurs inscrits, dans l'ordre d'inscription (copie non modifiable) */
    public List<NetworkObserver> observers() {
        return List.copyOf(observers);
    }

    /**
     * Notifie tous les observateurs d'un changement d'etat <b>deja applique</b>.
     *
     * <p>La liste interne est un {@link CopyOnWriteArrayList} : l'iteration est
     * stable meme si un observateur s'inscrit/se desinscrit pendant la
     * notification (aucune {@code ConcurrentModificationException}).
     *
     * <p><b>Isolation des erreurs :</b> une {@link RuntimeException} levee par
     * un observateur est interceptee ; la transition est deja effectuee et les
     * observateurs suivants sont notifies normalement.
     */
    private void notifyStateChanged(NetworkStateType previous, NetworkStateType current) {
        if (observers.isEmpty()) {
            return;
        }
        NetworkEvent event = new NetworkEvent(previous, current, ++eventSequence);
        for (NetworkObserver observer : observers) {
            try {
                observer.onStateChanged(event);
            } catch (RuntimeException ignored) {
                // Un observateur defaillant ne doit pas compromettre la
                // transition ni la notification des autres observateurs.
            }
        }
    }

    // ---------------- Pattern State (transitions) ----------------

    /**
     * Entraine le reseau (nom de l'examen). Equivalent a {@link #fit}.
     *
     * <p>Cycle <b>Construction -> Training -> Trained</b>, sans raccourci.
     *
     * @param inputs  echantillons d'entree (non null, non vide, taille = entree, finis)
     * @param targets sorties attendues (non null, meme nombre, taille = sortie, finis)
     * @throws InvalidNetworkStateException si l'etat courant interdit l'entrainement
     * @throws InvalidInputException        si les donnees sont invalides (etat inchange)
     */
    @Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
    public void train(double[][] inputs, double[][] targets) {
        runTraining("train", inputs, targets);
    }

    /**
     * Entraine le reseau (nom de l'examen). Equivalent a {@link #train}.
     *
     * <p>Cycle <b>Construction -> Training -> Trained</b>, sans raccourci
     * (ajustement Phase 4 : pas de contournement de l'etat {@code Training}).
     *
     * @param inputs  echantillons d'entree
     * @param targets sorties attendues
     * @throws InvalidNetworkStateException si l'etat courant interdit l'entrainement
     * @throws InvalidInputException        si les donnees sont invalides (etat inchange)
     */
    @Secured(roles = {"ADMIN", "DATA_SCIENTIST"})
    public void fit(double[][] inputs, double[][] targets) {
        runTraining("fit", inputs, targets);
    }

    /**
     * Logique d'entrainement centralisee, partagee par {@code train} et
     * {@code fit}. Valide AVANT toute transition ; {@code doTraining} est
     * execute en etat {@code Training} ; transition {@code Training -> Trained}.
     */
    private void runTraining(String operation, double[][] inputs, double[][] targets) {
        if (!state.canTrain()) {
            throw new InvalidNetworkStateException(
                    operation + " interdit en etat " + state.type()
                            + " ; autorise uniquement en CONSTRUCTION.");
        }
        validateTrainingData(inputs, targets);

        transitionTo(NetworkStateType.TRAINING);
        doTraining(inputs, targets);          // execute en etat TRAINING
        transitionTo(NetworkStateType.TRAINED);
    }

    /**
     * Hook d'extension d'entrainement. <b>NO-OP par defaut = simulation /
     * point d'extension, PAS un veritable algorithme d'apprentissage</b>
     * (aucune bibliotheque ML, rien n'est appris, aucun poids modifie).
     *
     * <p>Execute en etat {@link NetworkStateType#TRAINING}. Surcharger pour
     * brancher un vrai algorithme (ex. backpropagation) ; tout poids modifie
     * doit rester dans [0,1]. Si une implementation propage une exception, le
     * reseau n'est <b>pas</b> marque {@code Trained} (et reste {@code Training}).
     * Limitation documentee (Phase 4 + README).
     *
     * @param inputs  echantillons d'entree valides
     * @param targets sorties attendues valides
     */
    protected void doTraining(double[][] inputs, double[][] targets) {
        // no-op : simulation / hook d'extension, pas un apprentissage reel.
    }

    /**
     * Transition centralisee et validee. NON exposee publiquement pour
     * empecher toute transition incoherente.
     *
     * <p>Si la cible est l'etat courant, aucun changement n'a lieu : la methode
     * ne fait rien et <b>aucune notification</b> n'est emise. Sinon la
     * transition est validee, appliquee, puis les observateurs sont notifies.
     *
     * @param target etat cible
     * @throws InvalidNetworkStateException si la transition est interdite
     */
    private void transitionTo(NetworkStateType target) {
        Objects.requireNonNull(target, "target ne peut pas etre null");
        NetworkStateType previous = state.type();
        if (previous == target) {
            return; // pas de changement d'etat -> pas de notification
        }
        if (!state.canTransitionTo(target)) {
            throw new InvalidNetworkStateException(
                    "Transition interdite : " + previous + " -> " + target);
        }
        this.state = NetworkState.forType(target);
        notifyStateChanged(previous, target);
    }

    private void validateTrainingData(double[][] inputs, double[][] targets) {
        Objects.requireNonNull(inputs, "inputs ne peut pas etre null");
        Objects.requireNonNull(targets, "targets ne peut pas etre null");
        if (inputs.length == 0) {
            throw new InvalidInputException("Au moins un echantillon d'entrainement requis");
        }
        if (inputs.length != targets.length) {
            throw new InvalidInputException(
                    "Nombre d'entrees (" + inputs.length + ") != nombre de cibles (" + targets.length + ")");
        }
        int inSize = inputLayer().size();
        int outSize = outputLayer().size();
        for (int i = 0; i < inputs.length; i++) {
            checkSample(inputs[i], inSize, "entree", i);
            checkSample(targets[i], outSize, "cible", i);
        }
    }

    private static void checkSample(double[] sample, int expectedSize, String kind, int index) {
        if (sample == null) {
            throw new InvalidInputException(kind + " null a l'echantillon " + index);
        }
        if (sample.length != expectedSize) {
            throw new InvalidInputException(
                    kind + " taille " + sample.length + " != " + expectedSize + " (echantillon " + index + ")");
        }
        for (int j = 0; j < sample.length; j++) {
            double v = sample[j];
            if (Double.isNaN(v) || Double.isInfinite(v)) {
                throw new InvalidInputException(kind + " non finie (echantillon " + index + ", index " + j + ") : " + v);
            }
        }
    }

    // ---------------- Propagation avant ----------------

    /**
     * Propagation avant : applique l'entree, propage couche par couche.
     *
     * <p><b>Autorisee uniquement en etat {@link NetworkStateType#TRAINED}.</b>
     *
     * @param input vecteur de taille {@link InputLayer#size()} ; valeurs finies
     * @return sortie du reseau (tableau de taille {@link OutputLayer#size()})
     * @throws InvalidNetworkStateException si le reseau n'est pas {@code Trained}
     * @throws InvalidInputException        si null, mauvaise dimension, valeur non finie
     */
    public double[] predict(double[] input) {
        if (!state.canPredict()) {
            throw new InvalidNetworkStateException(
                    "predict interdit en etat " + state.type()
                            + " ; le reseau doit etre TRAINED (appeler train() ou fit() d'abord).");
        }
        Objects.requireNonNull(input, "input ne peut pas etre null");
        InputLayer inputLayer = inputLayer();
        if (input.length != inputLayer.size()) {
            throw new InvalidInputException(
                    "Dimension d'entree invalide : " + input.length + " (attendu " + inputLayer.size() + ")");
        }
        inputLayer.setInputs(input);
        // On propage via la couche de la liste (eventuellement decoree) et non
        // via inputLayer() qui pointe sur le composant reel : les decorateurs
        // de la couche d'entree doivent s'appliquer.
        double[] current = layers.get(0).forward();
        for (int i = 1; i < layers.size(); i++) {
            current = layers.get(i).forward();
        }
        return current;
    }
}
