package com.example.neuralnetwork.security;

import java.util.Objects;
import java.util.Optional;
import java.util.function.Supplier;

/**
 * Stockage du {@link SecurityContext} courant, <b>par thread</b>
 * ({@link ThreadLocal}).
 *
 * <p><b>Nettoyage :</b> {@link #clear()} supprime le contexte du thread
 * courant. Les helpers {@link #callAs(SecurityContext, Supplier)} et
 * {@link #runAs(SecurityContext, Runnable)} installent un contexte
 * temporairement et le <b>restaurent dans un {@code finally}</b> : le contexte
 * precedent est retabli, ou supprime s'il n'y en avait pas. Une exception dans
 * l'action ne provoque donc pas de fuite.
 *
 * <p><b>Limites pedagogiques :</b> {@code ThreadLocal} n'est pas propage aux
 * threads enfants ni aux pools de threads ; il faut nettoyer explicitement
 * dans un {@code finally} (ou utiliser les helpers). Il ne s'agit pas de Spring
 * Security et il n'existe aucun systeme reel de gestion des utilisateurs.
 */
public final class SecurityContextHolder {

    private static final ThreadLocal<SecurityContext> CURRENT = new ThreadLocal<>();

    private SecurityContextHolder() {
    }

    /**
     * Installe le contexte du thread courant.
     *
     * @param context contexte non null
     */
    public static void setContext(SecurityContext context) {
        CURRENT.set(Objects.requireNonNull(context, "context ne peut pas etre null"));
    }

    /** @return contexte courant, ou vide si aucun utilisateur n'est authentifie */
    public static Optional<SecurityContext> getContext() {
        return Optional.ofNullable(CURRENT.get());
    }

    /** @return true si un contexte est installe sur le thread courant */
    public static boolean isAuthenticated() {
        return CURRENT.get() != null;
    }

    /** Supprime le contexte du thread courant (aucune fuite vers l'execution suivante). */
    public static void clear() {
        CURRENT.remove();
    }

    /**
     * Execute une action avec un contexte temporaire, puis restaure l'etat
     * precedent dans un {@code finally}.
     *
     * @param context contexte temporaire
     * @param action  action a executer
     */
    public static void runAs(SecurityContext context, Runnable action) {
        Objects.requireNonNull(action, "action ne peut pas etre null");
        callAs(context, () -> {
            action.run();
            return null;
        });
    }

    /**
     * Execute une action avec un contexte temporaire et renvoie son resultat.
     * Le contexte precedent est restaure dans un {@code finally}, meme si
     * l'action leve une exception.
     *
     * @param context contexte temporaire
     * @param action  action a executer
     * @param <T>     type du resultat
     * @return resultat de l'action
     */
    public static <T> T callAs(SecurityContext context, Supplier<T> action) {
        Objects.requireNonNull(context, "context ne peut pas etre null");
        Objects.requireNonNull(action, "action ne peut pas etre null");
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
}
