import { useEffect, useState } from 'react'
import { Check, Clock, UserCheck, Users, X } from 'lucide-react'
import { api } from '../api'

export default function Admin() {
  const [users, setUsers] = useState(null)
  const [view, setView] = useState('pending')
  const [error, setError] = useState('')

  const load = () => api.users().then(setUsers).catch((e) => setError(e.message))
  useEffect(() => { load() }, [])

  const act = async (fn, id) => {
    setError('')
    try { await fn(id); await load() } catch (e) { setError(e.message) }
  }

  const pending = users?.filter((u) => !u.approved) || []
  const approved = users?.filter((u) => u.approved) || []
  const list = view === 'pending' ? pending : approved

  return (
    <section className="container dash">
      <div className="dash-head">
        <div>
          <span className="eyebrow">Admin</span>
          <h1>Account approvals</h1>
        </div>
      </div>

      <div className="admin-stats">
        <div className="card mini"><Users size={22} /><strong>{users?.length ?? '–'}</strong><span>total users</span></div>
        <div className="card mini warn"><Clock size={22} /><strong>{pending.length}</strong><span>awaiting approval</span></div>
        <div className="card mini ok"><UserCheck size={22} /><strong>{approved.length}</strong><span>active</span></div>
      </div>

      <div className="card">
        <div className="table-tools">
          <div className="tabs tabs-sm">
            <button className={view === 'pending' ? 'active' : ''} onClick={() => setView('pending')}>Pending ({pending.length})</button>
            <button className={view === 'approved' ? 'active' : ''} onClick={() => setView('approved')}>Approved ({approved.length})</button>
          </div>
        </div>
        {error && <div className="alert alert-error">{error}</div>}
        {!users ? (
          <div className="center pad"><span className="spinner" /></div>
        ) : list.length === 0 ? (
          <div className="empty"><UserCheck size={40} /><p>{view === 'pending' ? 'No one is waiting. All caught up!' : 'No approved users yet.'}</p></div>
        ) : (
          <div className="table-wrap stack">
            <table>
              <thead><tr><th>User</th><th>Email</th><th>Mobile</th><th>Address</th><th>Status</th><th /></tr></thead>
              <tbody>
                {list.map((u) => (
                  <tr key={u.id}>
                    <td data-label="User"><span className="user-cell"><span className="avatar">{u.username[0].toUpperCase()}</span>{u.username}</span></td>
                    <td data-label="Email">{u.email}</td>
                    <td data-label="Mobile">{u.mobile}</td>
                    <td data-label="Address">{u.address}</td>
                    <td data-label="Status">{u.approved
                      ? <span className="pill" style={{ color: 'var(--pos)', background: 'var(--pos-soft)' }}>Active</span>
                      : <span className="pill" style={{ color: 'var(--cs)', background: 'var(--cs-soft)' }}>Pending</span>}</td>
                    <td className="row-actions">
                      {!u.approved && (
                        <button className="btn btn-primary btn-sm" onClick={() => act(api.approve, u.id)}><Check size={15} /> Approve</button>
                      )}
                      <button className="btn btn-danger btn-sm"
                        onClick={() => window.confirm(`Remove ${u.username}?`) && act(api.removeUser, u.id)}>
                        <X size={15} /> {u.approved ? 'Remove' : 'Reject'}
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </section>
  )
}
